"""SupplyPrescript FastAPI application: predict -> prescribe -> decide -> learn."""

from __future__ import annotations

import dataclasses
import os
import sqlite3
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Iterator, Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from backend import closed_loop, db
from ml.data import shipment_features
from ml.optimizer import ACTIONS, Constraints, baseline_cost, prescribe
from ml.predict import load_bundle, predict

BASE_DIR = Path(__file__).resolve().parents[1]
DATABASE_PATH = BASE_DIR / "data" / "supplyprescript.db"
DATA_PATH = BASE_DIR / "data" / "sample_shipments.csv"
MODEL_PATH = BASE_DIR / "ml" / "artifacts" / "delay_model.joblib"
MISSING_MODEL_DETAIL = "Model not trained yet. Run: python -m ml.train_model"
PREDICTION_KEYS = ["delay_probability", "is_delayed", "predicted_delay_days", "expected_delay_days", "risk_level"]
HIDDEN_SHIPMENT_FIELDS = {"actual_delivery_date"}  # post-outcome field, never shown before the fact
DEFAULT_CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


def cors_origins() -> list[str]:
    """Allowed dashboard origins: comma-separated SUPPLYPRESCRIPT_CORS_ORIGINS, else localhost:3000."""
    raw = os.environ.get("SUPPLYPRESCRIPT_CORS_ORIGINS", "")
    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


# --------------------------------------------------------------------------- request bodies

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class StrictBody(BaseModel):
    """Request body that rejects unknown keys, so a typo like ``budjet`` is a 422, not ignored."""

    model_config = ConfigDict(extra="forbid")


class ShipmentInput(StrictBody):
    supplier: Name
    product: Name
    shipping_method: Name
    order_date: date
    promised_delivery_date: date
    shipping_cost: float = Field(ge=0)
    weather_disruption: int = Field(ge=0, le=1)
    port_congestion: int = Field(ge=0, le=1)
    supplier_disruption: int = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _dates_in_order(self):
        if self.promised_delivery_date < self.order_date:
            raise ValueError("promised_delivery_date cannot be before order_date")
        return self


class ConstraintsInput(StrictBody):
    budget: float | None = Field(default=None, ge=0)
    max_delay_days: float | None = Field(default=None, ge=0)
    daily_delay_penalty: float | None = Field(default=None, ge=0)
    order_value: float | None = Field(default=None, ge=0)


class DecisionInput(StrictBody):
    prescription_id: int
    option_rank: int = Field(ge=1)
    decided_by: Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)] | None = None

    @model_validator(mode="after")
    def _blank_decider_is_none(self):
        if self.decided_by == "":
            self.decided_by = None
        return self


class OutcomeInput(StrictBody):
    actual_cost: float = Field(ge=0)
    actual_delay_days: float = Field(ge=0)


class EvaluateInput(StrictBody):
    force: bool = False


# --------------------------------------------------------------------------- model holder


class ModelStore:
    """Loads the model bundle lazily and reloads it when the artifact changes on disk."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._bundle: dict | None = None
        self._mtime: float | None = None
        self._lock = threading.Lock()

    def get(self) -> dict | None:
        with self._lock:
            if not self.path.exists():
                self._bundle, self._mtime = None, None
                return None
            mtime = self.path.stat().st_mtime
            if self._bundle is None or mtime != self._mtime:
                try:
                    self._bundle = load_bundle(self.path)
                    self._mtime = mtime
                except FileNotFoundError:
                    self._bundle, self._mtime = None, None
            return self._bundle

    def reload(self) -> dict | None:
        with self._lock:
            self._bundle, self._mtime = None, None
        return self.get()

    def require(self) -> dict:
        bundle = self.get()
        if bundle is None:
            raise HTTPException(status_code=503, detail=MISSING_MODEL_DETAIL)
        return bundle


def _public_shipment(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in HIDDEN_SHIPMENT_FIELDS}


def _predict_records(bundle: dict, records: list[dict]) -> list[dict]:
    if not records:
        return []
    features = pd.concat([shipment_features(r) for r in records], ignore_index=True)
    return [db.to_jsonable(p) for p in predict(bundle, features)]


def _action_labels() -> dict[str, str]:
    return {key: action.label for key, action in ACTIONS.items()}


# --------------------------------------------------------------------------- app factory


def create_app(
    database_path: Path = DATABASE_PATH,
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> FastAPI:
    database_path, data_path, model_path = Path(database_path), Path(data_path), Path(model_path)
    models = ModelStore(model_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        conn = db.connect(database_path)
        try:
            db.init_db(conn, ACTIONS.keys())
            db.seed_shipments(conn, data_path)
            bundle = models.get()
            if bundle is not None and db.count_model_runs(conn) == 0:
                metrics = dict(bundle.get("metrics") or {})
                metrics.setdefault("version", bundle.get("version"))
                db.record_model_run(conn, db.to_jsonable(metrics), db.max_feedback_id(conn))
        finally:
            conn.close()
        yield

    app = FastAPI(
        title="SupplyPrescript API",
        description="Closed-loop prescriptive analytics for supply-chain delays",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Total-Count"],
    )
    app.state.models = models
    app.state.database_path = database_path
    app.state.data_path = data_path
    app.state.model_path = model_path

    def get_conn() -> Iterator[sqlite3.Connection]:
        conn = db.connect(database_path)
        try:
            yield conn
        finally:
            conn.close()

    def shipment_or_404(conn: sqlite3.Connection, shipment_id: str) -> dict:
        shipment = db.get_shipment(conn, shipment_id)
        if shipment is None:
            raise HTTPException(status_code=404, detail=f"Shipment {shipment_id} not found")
        return shipment

    # ------------------------------------------------------------------ pages / health

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return HOME_PAGE

    @app.get("/api/health")
    def health(conn: sqlite3.Connection = Depends(get_conn)) -> dict:
        bundle = models.get()
        return {
            "status": "ok",
            "model_loaded": bundle is not None,
            "model_version": bundle.get("version") if bundle else None,
            "shipments": db.count_shipments(conn),
            "pending_decisions": len(db.pending_decisions(conn)),
        }

    # ------------------------------------------------------------------ shipments

    @app.get("/api/shipments")
    def shipments(
        response: Response,
        limit: int = Query(50, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        supplier: str | None = Query(None, max_length=64),
        shipping_method: str | None = Query(None, max_length=64),
        risk_level: Literal["low", "medium", "high"] | None = None,
        conn: sqlite3.Connection = Depends(get_conn),
    ) -> list[dict]:
        rows = db.list_shipments(conn, limit, offset, supplier, shipping_method)
        response.headers["X-Total-Count"] = str(db.count_shipments(conn, supplier, shipping_method))
        bundle = models.get()
        predictions = _predict_records(bundle, rows) if bundle else [{} for _ in rows]
        result = [
            {**_public_shipment(row), **{k: pred.get(k) for k in PREDICTION_KEYS}}
            for row, pred in zip(rows, predictions)
        ]
        if risk_level is not None:  # applied to the requested page, after scoring
            result = [r for r in result if r["risk_level"] == risk_level]
        return result

    @app.get("/api/shipments/{shipment_id}")
    def shipment_detail(shipment_id: str, conn: sqlite3.Connection = Depends(get_conn)) -> dict:
        shipment = shipment_or_404(conn, shipment_id)
        bundle = models.require()
        return {**_public_shipment(shipment), **_predict_records(bundle, [shipment])[0]}

    @app.post("/api/predict")
    def predict_shipment(body: ShipmentInput) -> dict:
        bundle = models.require()
        record = body.model_dump()
        record["order_date"] = str(body.order_date)
        record["promised_delivery_date"] = str(body.promised_delivery_date)
        return _predict_records(bundle, [record])[0]

    # ------------------------------------------------------------------ prescriptions & decisions

    @app.get("/api/actions")
    def actions(conn: sqlite3.Connection = Depends(get_conn)) -> list[dict]:
        """Mitigation catalog the optimizer chooses from, with the current cost multipliers."""
        multipliers = db.calibration_multipliers(conn)
        return [
            {
                **dataclasses.asdict(action),
                "cost_multiplier": multipliers.get(key, 1.0),
            }
            for key, action in ACTIONS.items()
        ]

    @app.post("/api/shipments/{shipment_id}/prescriptions")
    def create_prescription(
        shipment_id: str,
        body: ConstraintsInput | None = None,
        conn: sqlite3.Connection = Depends(get_conn),
    ) -> dict:
        shipment = shipment_or_404(conn, shipment_id)
        bundle = models.require()
        prediction = _predict_records(bundle, [shipment])[0]
        overrides = {k: v for k, v in (body.model_dump() if body else {}).items() if v is not None}
        constraints = Constraints(**overrides)
        calibration = db.calibration_multipliers(conn)
        options = db.to_jsonable(
            prescribe(prediction["predicted_delay_days"], prediction["delay_probability"], constraints, calibration)
        )
        baseline = float(baseline_cost(prediction["predicted_delay_days"], prediction["delay_probability"], constraints))
        constraints_dict = db.to_jsonable(dataclasses.asdict(constraints))
        prescription_id = db.insert_prescription(
            conn,
            shipment_id=shipment_id,
            model_version=bundle.get("version"),
            constraints=constraints_dict,
            prediction=prediction,
            calibration=calibration,
            baseline_cost=baseline,
            options=options,
        )
        return {
            "prescription_id": prescription_id,
            "shipment_id": shipment_id,
            "prediction": prediction,
            "constraints": constraints_dict,
            "baseline_cost": round(baseline, 2),
            "options": options,
        }

    @app.post("/api/decisions", status_code=201)
    def create_decision(body: DecisionInput, conn: sqlite3.Connection = Depends(get_conn)) -> dict:
        prescription = db.get_prescription(conn, body.prescription_id)
        if prescription is None:
            raise HTTPException(status_code=404, detail=f"Prescription {body.prescription_id} not found")
        option = next((o for o in prescription["options"] if int(o["rank"]) == body.option_rank), None)
        if option is None:
            raise HTTPException(
                status_code=422,
                detail=f"Prescription {body.prescription_id} has no option with rank {body.option_rank}",
            )
        decision_id = db.insert_decision(conn, prescription=prescription, option=option, decided_by=body.decided_by)
        return db.get_decision(conn, decision_id)

    @app.get("/api/decisions")
    def decisions(
        status: Literal["pending", "evaluated"] | None = None,
        conn: sqlite3.Connection = Depends(get_conn),
    ) -> list[dict]:
        return db.list_decisions(conn, status)

    @app.get("/api/decisions/{decision_id}")
    def decision_detail(decision_id: int, conn: sqlite3.Connection = Depends(get_conn)) -> dict:
        record = db.get_decision(conn, decision_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Decision {decision_id} not found")
        return record

    @app.post("/api/decisions/{decision_id}/outcome")
    def decision_outcome(
        decision_id: int, body: OutcomeInput, conn: sqlite3.Connection = Depends(get_conn)
    ) -> dict:
        existing = db.get_decision(conn, decision_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Decision {decision_id} not found")
        if existing["status"] == "evaluated":
            # A second outcome would double-count calibration and feedback rows.
            raise HTTPException(status_code=409, detail=f"Decision {decision_id} already has an outcome")
        return closed_loop.record_manual_outcome(conn, decision_id, body.actual_cost, body.actual_delay_days)

    # ------------------------------------------------------------------ closed loop & analytics

    @app.post("/api/closed-loop/evaluate")
    def evaluate(body: EvaluateInput | None = None, conn: sqlite3.Connection = Depends(get_conn)) -> dict:
        result = closed_loop.run_closed_loop(
            conn, data_path=data_path, model_path=model_path, force=bool(body and body.force)
        )
        if result["retrained"]:
            models.reload()
        return result

    @app.get("/api/analytics/roi")
    def roi(conn: sqlite3.Connection = Depends(get_conn)) -> dict:
        return closed_loop.roi_analytics(conn, _action_labels())

    @app.get("/api/calibration")
    def calibration(conn: sqlite3.Connection = Depends(get_conn)) -> dict:
        labels = _action_labels()
        stored = db.get_calibration(conn)
        keys = list(labels) + [k for k in stored if k not in labels]
        return {
            key: {
                "label": labels.get(key, key),
                "multiplier": stored.get(key, {}).get("multiplier", 1.0),
                "observations": stored.get(key, {}).get("observations", 0),
            }
            for key in keys
        }

    @app.get("/api/model")
    def model_info(conn: sqlite3.Connection = Depends(get_conn)) -> dict:
        bundle = models.get()
        return {
            "version": bundle.get("version") if bundle else None,
            "metrics": db.to_jsonable(bundle.get("metrics")) if bundle else None,
            "runs": db.list_model_runs(conn),
        }

    @app.post("/api/model/retrain")
    def model_retrain(conn: sqlite3.Connection = Depends(get_conn)) -> dict:
        metrics = closed_loop.retrain(conn, data_path, model_path, trigger="manual")
        models.reload()
        return metrics

    return app


HOME_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shipment delay lookup</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 640px; margin: 2rem auto; padding: 0 1rem; color: #1f2933; }
  input, button { font: inherit; padding: .4rem .6rem; }
  pre { background: #f3f4f6; padding: 1rem; border-radius: 6px; overflow-x: auto; }
</style>
</head>
<body>
<h1>Shipment delay lookup</h1>
<p>SupplyPrescript API. Enter a shipment id (e.g. SP-00001) to see its delay prediction.
The full dashboard runs at <a href="http://localhost:3000">localhost:3000</a>; API docs at <a href="/docs">/docs</a>.</p>
<form id="lookup">
  <input id="sid" value="SP-00001" aria-label="Shipment id">
  <button type="submit">Look up</button>
</form>
<pre id="out">-</pre>
<script>
document.getElementById("lookup").addEventListener("submit", async (event) => {
  event.preventDefault();
  const id = encodeURIComponent(document.getElementById("sid").value.trim());
  const response = await fetch(`/api/shipments/${id}`);
  document.getElementById("out").textContent = JSON.stringify(await response.json(), null, 2);
});
</script>
</body>
</html>
"""

app = create_app(DATABASE_PATH, DATA_PATH, MODEL_PATH)
