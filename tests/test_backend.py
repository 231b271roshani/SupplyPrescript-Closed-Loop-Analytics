"""End-to-end tests for the operational API and the closed loop."""

import shutil
import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from ml.data import generate_sample_data
from ml.train_model import train_model

PRESSURE = {"budget": 20000, "max_delay_days": 7, "daily_delay_penalty": 40000, "order_value": 100000}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    base = tmp_path_factory.mktemp("trained")
    data_path = base / "sample.csv"
    generate_sample_data(data_path, rows=160)
    train_model(data_path, base / "artifacts")
    return data_path, base / "artifacts" / "delay_model.joblib"


@pytest.fixture
def env(tmp_path, trained):
    data_path, model_source = trained
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    model_path = model_dir / "delay_model.joblib"
    shutil.copyfile(model_source, model_path)
    database_path = tmp_path / "ops.db"
    app = create_app(database_path, data_path, model_path)
    with TestClient(app) as client:
        yield client, database_path


def _risky_shipment_ids(client, count=10):
    rows = client.get("/api/shipments", params={"limit": 160}).json()
    rows.sort(key=lambda r: -(r["delay_probability"] * r["predicted_delay_days"]))
    return [r["shipment_id"] for r in rows[:count]]


def _prescribe(client, shipment_id, body=PRESSURE):
    response = client.post(f"/api/shipments/{shipment_id}/prescriptions", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _air_decision(client, shipment_id):
    """Execute an option that uses air freight; returns the decision record or None."""
    prescription = _prescribe(client, shipment_id)
    for option in prescription["options"]:
        if any(a["key"] == "air_freight" for a in option["actions"]):
            response = client.post(
                "/api/decisions",
                json={"prescription_id": prescription["prescription_id"], "option_rank": option["rank"]},
            )
            assert response.status_code == 201
            return response.json()
    return None


def test_health_and_shipment_listing(env):
    client, _ = env
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["model_loaded"] is True and health["model_version"]
    assert health["shipments"] == 160 and health["pending_decisions"] == 0
    rows = client.get("/api/shipments", params={"limit": 5, "offset": 2}).json()
    assert [r["shipment_id"] for r in rows] == [f"SP-{i:05d}" for i in range(3, 8)]
    assert {"delay_probability", "predicted_delay_days", "risk_level"} <= set(rows[0])
    listing = client.get("/api/shipments", params={"supplier": "deltasource", "limit": 500})
    delta = listing.json()
    assert delta and {r["supplier"] for r in delta} == {"DeltaSource"}
    assert int(listing.headers["X-Total-Count"]) == len(delta)
    air = client.get("/api/shipments", params={"shipping_method": "Air", "supplier": "DeltaSource"}).json()
    assert {(r["supplier"], r["shipping_method"]) for r in air} <= {("DeltaSource", "Air")}
    assert client.get("/api/shipments", params={"limit": 1}).headers["X-Total-Count"] == "160"
    everything = client.get("/api/shipments", params={"limit": 160}).json()
    for level in ("low", "medium", "high"):
        subset = client.get("/api/shipments", params={"limit": 160, "risk_level": level}).json()
        assert subset == [r for r in everything if r["risk_level"] == level]
    assert client.get("/api/shipments", params={"risk_level": "extreme"}).status_code == 422
    detail = client.get("/api/shipments/SP-00003").json()
    assert detail["risk_level"] in {"low", "medium", "high"}
    assert detail["expected_delay_days"] >= 0


def test_action_catalog(env):
    client, _ = env
    catalog = client.get("/api/actions").json()
    assert [a["key"] for a in catalog] == [
        "air_freight", "secondary_supplier", "split_shipment", "expedite_customs", "delay_launch",
    ]
    air = catalog[0]
    assert air["label"] == "Air Freight" and air["fixed_cost"] == 15000.0
    assert air["cost_multiplier"] == 1.0
    assert all(0 < a["capacity"] <= 1 for a in catalog)


def test_predict_endpoint(env):
    client, _ = env
    body = {
        "supplier": "DeltaSource", "product": "Sensors", "shipping_method": "Ocean",
        "order_date": "2025-01-01", "promised_delivery_date": "2025-01-25", "shipping_cost": 240,
        "weather_disruption": 1, "port_congestion": 1, "supplier_disruption": 1,
    }
    result = client.post("/api/predict", json=body).json()
    assert 0 <= result["delay_probability"] <= 1
    assert isinstance(result["is_delayed"], bool)
    bad = dict(body, promised_delivery_date="2024-12-01")
    assert client.post("/api/predict", json=bad).status_code == 422
    assert client.post("/api/predict", json=dict(body, supplier="   ")).status_code == 422
    padded = client.post("/api/predict", json=dict(body, supplier="  DeltaSource  ")).json()
    assert padded == result


def test_prescriptions_respect_budget_and_are_stored(env):
    client, database_path = env
    for shipment_id in _risky_shipment_ids(client, 3):
        for budget in (3000, 20000):
            body = dict(PRESSURE, budget=budget)
            prescription = _prescribe(client, shipment_id, body)
            assert len(prescription["options"]) <= 3
            assert prescription["constraints"]["budget"] == budget
            for option in prescription["options"]:
                assert option["action_cost"] <= budget
                assert option["within_budget"] is True
            assert [o["rank"] for o in prescription["options"]] == list(range(1, len(prescription["options"]) + 1))
    # defaults when the body is omitted
    default = client.post("/api/shipments/SP-00001/prescriptions").json()
    assert default["constraints"]["budget"] == 20000.0
    with sqlite3.connect(database_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM prescriptions").fetchone()[0] == 7


def test_write_back_check_decision_is_inserted(env):
    client, database_path = env
    prescription = _prescribe(client, _risky_shipment_ids(client, 1)[0])
    assert prescription["options"]
    option = prescription["options"][0]

    response = client.post(
        "/api/decisions",
        json={"prescription_id": prescription["prescription_id"], "option_rank": 1, "decided_by": "ops-lead"},
    )
    assert response.status_code == 201
    record = response.json()
    assert record["status"] == "pending"
    assert record["followed_recommendation"] is True
    assert record["estimated_cost"] == option["action_cost"]
    assert record["actual_cost"] is None and record["savings"] is None

    # Query the SQLite file directly -- the row must really be there.
    with sqlite3.connect(database_path) as conn:
        row = conn.execute(
            "SELECT prescription_id, shipment_id, option_rank, decided_by, status, estimated_cost"
            " FROM decisions WHERE decision_id = ?",
            (record["decision_id"],),
        ).fetchone()
    assert row == (
        prescription["prescription_id"], prescription["shipment_id"], 1, "ops-lead", "pending",
        option["action_cost"],
    )
    assert client.get("/api/decisions").json()[0]["decision_id"] == record["decision_id"]
    assert client.get(f"/api/decisions/{record['decision_id']}").json() == record
    assert client.get("/api/decisions/999").status_code == 404


def test_manual_outcome_entry(env):
    client, database_path = env
    prescription = _prescribe(client, _risky_shipment_ids(client, 1)[0])
    decision = client.post(
        "/api/decisions", json={"prescription_id": prescription["prescription_id"], "option_rank": 1}
    ).json()

    response = client.post(
        f"/api/decisions/{decision['decision_id']}/outcome",
        json={"actual_cost": 1000.0, "actual_delay_days": 0.5},
    )
    assert response.status_code == 200
    record = response.json()
    penalty = PRESSURE["daily_delay_penalty"]
    assert record["status"] == "evaluated"
    assert record["realized_total_cost"] == pytest.approx(1000.0 + 0.5 * penalty)
    assert record["savings"] == pytest.approx(record["baseline_cost"] - record["realized_total_cost"])
    assert record["positive_outcome"] is (record["savings"] > 0)
    with sqlite3.connect(database_path) as conn:
        assert conn.execute("SELECT status, actual_cost FROM decisions").fetchone() == ("evaluated", 1000.0)
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1

    evaluated = client.get("/api/decisions", params={"status": "evaluated"}).json()
    assert [d["decision_id"] for d in evaluated] == [decision["decision_id"]]
    assert client.get("/api/decisions", params={"status": "pending"}).json() == []
    assert client.get("/api/decisions", params={"status": "bogus"}).status_code == 422

    # A second outcome for the same decision is rejected and changes nothing.
    again = client.post(
        f"/api/decisions/{decision['decision_id']}/outcome",
        json={"actual_cost": 5.0, "actual_delay_days": 0.0},
    )
    assert again.status_code == 409
    with sqlite3.connect(database_path) as conn:
        assert conn.execute("SELECT actual_cost FROM decisions").fetchone() == (1000.0,)
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1


def test_not_found_and_validation_errors(env):
    client, _ = env
    assert client.post("/api/shipments/nope/prescriptions", json={}).status_code == 404
    assert client.post("/api/decisions", json={"prescription_id": 999, "option_rank": 1}).status_code == 404
    assert client.post("/api/decisions/999/outcome", json={"actual_cost": 1, "actual_delay_days": 0}).status_code == 404
    prescription = _prescribe(client, "SP-00001")
    assert client.post(
        "/api/decisions", json={"prescription_id": prescription["prescription_id"], "option_rank": 9}
    ).status_code == 422
    typo = client.post("/api/shipments/SP-00001/prescriptions", json={"budjet": 100})
    assert typo.status_code == 422 and "budjet" in typo.text
    too_long = {"prescription_id": prescription["prescription_id"], "option_rank": 1, "decided_by": "x" * 101}
    assert client.post("/api/decisions", json=too_long).status_code == 422
    blank = client.post(
        "/api/decisions",
        json={"prescription_id": prescription["prescription_id"], "option_rank": 1, "decided_by": "   "},
    )
    assert blank.status_code == 201 and blank.json()["decided_by"] is None


def test_closed_loop_calibrates_air_freight_and_roi_is_consistent(env):
    client, database_path = env
    decisions = [d for d in (_air_decision(client, sid) for sid in _risky_shipment_ids(client, 6)) if d]
    assert len(decisions) >= 3, "expected air-freight plans for high-risk shipments"

    # Not forced: decisions are younger than the evaluation horizon.
    assert client.post("/api/closed-loop/evaluate", json={}).json()["evaluated"] == 0

    result = client.post("/api/closed-loop/evaluate", json={"force": True}).json()
    assert result["evaluated"] == len(decisions)
    assert result["calibration"]["air_freight"] > 1.0
    assert result["calibration"]["delay_launch"] == 1.0

    calibration = client.get("/api/calibration").json()
    assert calibration["air_freight"]["multiplier"] == pytest.approx(result["calibration"]["air_freight"])
    assert calibration["air_freight"]["observations"] == len(decisions)
    assert calibration["air_freight"]["label"] == "Air Freight"

    records = client.get("/api/decisions").json()
    for record in records:
        assert record["status"] == "evaluated"
        assert record["actual_cost"] > record["estimated_cost"]  # air really costs ~1.2x
        assert record["savings"] == pytest.approx(record["baseline_cost"] - record["realized_total_cost"], abs=0.01)

    roi = client.get("/api/analytics/roi").json()
    assert roi["total_decisions"] == roi["evaluated"] == len(decisions)
    assert roi["pending"] == 0
    assert roi["total_savings"] == pytest.approx(sum(r["savings"] for r in records), abs=0.05)
    assert roi["positive_outcomes"] == sum(1 for r in records if r["positive_outcome"])
    assert roi["positive_rate"] == pytest.approx(roi["positive_outcomes"] / roi["evaluated"], abs=1e-4)
    expected_roi = sum(r["savings"] / r["realized_total_cost"] for r in records) / len(records)
    assert roi["avg_roi"] == pytest.approx(expected_roi, abs=1e-3)
    air = next(a for a in roi["by_action"] if a["key"] == "air_freight")
    assert air["decisions"] == len(decisions) and air["avg_cost_error_pct"] > 0
    assert [t["decision_id"] for t in roi["timeline"]] == sorted(r["decision_id"] for r in records)

    # Evaluating again is a no-op; deterministic outcomes are not re-simulated.
    assert client.post("/api/closed-loop/evaluate", json={"force": True}).json()["evaluated"] == 0


def test_retrain_triggers_after_enough_feedback(env):
    client, database_path = env
    initial = client.get("/api/model").json()
    assert len(initial["runs"]) == 1
    old_version = initial["version"]

    for shipment_id in _risky_shipment_ids(client, 10):
        prescription = _prescribe(client, shipment_id)
        rank = prescription["options"][-1]["rank"]
        assert client.post(
            "/api/decisions", json={"prescription_id": prescription["prescription_id"], "option_rank": rank}
        ).status_code == 201

    result = client.post("/api/closed-loop/evaluate", json={"force": True}).json()
    assert result["evaluated"] == 10
    assert result["retrained"] is True and result["retrain_reason"]
    assert result["metrics"]["trigger"] == "closed_loop"
    assert result["metrics"]["feedback_rows"] == 10

    model = client.get("/api/model").json()
    assert len(model["runs"]) == 2
    assert model["runs"][0]["trigger"] == "closed_loop"
    assert model["runs"][0]["feedback_rows"] == 10
    assert model["version"] == result["metrics"]["version"]
    assert old_version is not None
    with sqlite3.connect(database_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM model_runs").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 10

    # Feedback is consumed: no new rows -> no further retrain.
    assert client.post("/api/closed-loop/evaluate", json={"force": True}).json()["retrained"] is False

    # Manual retrain endpoint
    manual = client.post("/api/model/retrain").json()
    assert manual["trigger"] == "manual"
    assert len(client.get("/api/model").json()["runs"]) == 3


def test_endpoints_return_503_without_model(tmp_path, trained):
    data_path, _ = trained
    app = create_app(tmp_path / "ops.db", data_path, tmp_path / "missing" / "delay_model.joblib")
    with TestClient(app) as client:
        assert client.get("/api/health").json()["model_loaded"] is False
        rows = client.get("/api/shipments", params={"limit": 3}).json()
        assert rows[0]["delay_probability"] is None
        for response in (
            client.get("/api/shipments/SP-00001"),
            client.post("/api/shipments/SP-00001/prescriptions", json={}),
            client.post("/api/predict", json={
                "supplier": "Northstar", "product": "Sensors", "shipping_method": "Air",
                "order_date": "2025-01-01", "promised_delivery_date": "2025-01-05", "shipping_cost": 900,
                "weather_disruption": 0, "port_congestion": 0, "supplier_disruption": 0,
            }),
        ):
            assert response.status_code == 503
            assert "python -m ml.train_model" in response.json()["detail"]
        assert client.get("/api/model").json() == {"version": None, "metrics": None, "runs": []}
        assert client.get("/api/shipments/unknown").status_code == 404


def test_cors_origins_come_from_environment(monkeypatch, tmp_path, trained):
    from backend.main import DEFAULT_CORS_ORIGINS, cors_origins

    monkeypatch.delenv("SUPPLYPRESCRIPT_CORS_ORIGINS", raising=False)
    assert cors_origins() == DEFAULT_CORS_ORIGINS
    monkeypatch.setenv("SUPPLYPRESCRIPT_CORS_ORIGINS", " https://ops.example.com/ , http://localhost:4000,")
    assert cors_origins() == ["https://ops.example.com", "http://localhost:4000"]

    data_path, model_path = trained
    app = create_app(tmp_path / "ops.db", data_path, model_path)
    with TestClient(app) as client:
        headers = {"Origin": "https://ops.example.com", "Access-Control-Request-Method": "GET"}
        allowed = client.options("/api/health", headers=headers)
        assert allowed.headers["access-control-allow-origin"] == "https://ops.example.com"
        blocked = client.options("/api/health", headers={**headers, "Origin": "http://localhost:3000"})
        assert "access-control-allow-origin" not in blocked.headers


def test_schema_indexes_exist(env):
    _, database_path = env
    with sqlite3.connect(database_path) as conn:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert {
        "idx_decisions_status", "idx_prescriptions_shipment", "idx_decisions_prescription",
        "idx_decisions_shipment", "idx_feedback_decision", "idx_shipments_supplier",
    } <= names
