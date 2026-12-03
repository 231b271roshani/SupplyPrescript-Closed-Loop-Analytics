import json

import numpy as np
import pandas as pd
import pytest

from ml.data import FEATURES, generate_sample_data, load_and_prepare_data
from ml.optimizer import ACTIONS, Constraints, baseline_cost, prescribe
from ml.predict import HIGH_RISK_THRESHOLD, LOW_RISK_THRESHOLD, _risk_level, load_bundle, predict
from ml.train_model import main as train_main
from ml.train_model import train_model

ACTION_KEYS = {"air_freight", "secondary_supplier", "split_shipment", "expedite_customs", "delay_launch"}
OPTION_KEYS = {
    "rank", "label", "actions", "action_cost", "expected_delay_days", "days_saved",
    "delay_penalty_cost", "total_cost", "within_budget", "rationale",
}
METRIC_KEYS = {
    "model", "regressor", "version", "trigger", "trained_at", "random_state", "rows", "train_rows",
    "test_rows", "feedback_rows", "delayed_shipments", "delay_rate", "accuracy", "precision",
    "recall", "f1", "roc_auc", "mae_days",
}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("ml")
    data_path = root / "sample.csv"
    generate_sample_data(data_path, rows=200)
    metrics = train_model(data_path, root / "artifacts", trigger="test")
    return data_path, root / "artifacts", metrics


def test_bundle_contains_classifier_regressor_and_metrics(trained):
    _, artifact_dir, metrics = trained
    bundle = load_bundle(artifact_dir / "delay_model.joblib")
    assert {"classifier", "regressor", "features", "version", "metrics"} <= set(bundle)
    assert bundle["features"] == FEATURES
    assert bundle["version"] == metrics["version"] == bundle["metrics"]["version"]
    assert METRIC_KEYS <= set(metrics)
    assert metrics["model"] == "XGBoostClassifier"
    assert metrics["regressor"] == "XGBoostRegressor"
    assert metrics["trigger"] == "test"
    assert metrics["feedback_rows"] == 0
    assert metrics["mae_days"] >= 0
    assert json.loads((artifact_dir / "metrics.json").read_text()) == metrics


def test_extra_feedback_rows_are_added_to_training(trained, tmp_path):
    data_path, _, base = trained
    prepared = load_and_prepare_data(data_path)
    extra = prepared[FEATURES + ["days_late", "is_delayed"]].head(15).copy()
    extra["days_late"] = 9
    metrics = train_model(data_path, tmp_path, extra_data=extra, trigger="feedback")
    assert metrics["feedback_rows"] == 15
    assert metrics["train_rows"] == base["train_rows"] + 15
    assert metrics["test_rows"] == base["test_rows"]
    assert metrics["trigger"] == "feedback"


def test_train_cli_writes_artifacts_to_given_paths(tmp_path, capsys):
    data_path = tmp_path / "cli.csv"
    artifact_dir = tmp_path / "cli_artifacts"
    generate_sample_data(data_path, rows=120)
    metrics = train_main(["--data", str(data_path), "--artifacts", str(artifact_dir), "--trigger", "cli"])
    assert metrics["trigger"] == "cli"
    assert (artifact_dir / "delay_model.joblib").is_file()
    assert json.loads((artifact_dir / "metrics.json").read_text()) == metrics
    assert json.loads(capsys.readouterr().out) == metrics


def test_load_bundle_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "nope.joblib")


def test_predict_outputs_keys_and_ranges(trained):
    data_path, artifact_dir, _ = trained
    bundle = load_bundle(artifact_dir / "delay_model.joblib")
    frame = load_and_prepare_data(data_path)[FEATURES]
    results = predict(bundle, frame)
    assert len(results) == len(frame)
    for row in results:
        assert set(row) == {"delay_probability", "is_delayed", "predicted_delay_days", "expected_delay_days", "risk_level"}
        p = row["delay_probability"]
        assert 0 <= p <= 1
        assert row["is_delayed"] == (p >= 0.5)
        assert row["predicted_delay_days"] >= 0
        assert row["expected_delay_days"] == pytest.approx(p * row["predicted_delay_days"], abs=0.02)
        expected_level = "low" if p < 0.35 else "medium" if p < 0.65 else "high"
        assert row["risk_level"] == expected_level
    assert predict(bundle, frame.head(0)) == []


def test_predict_missing_feature_columns_raises_value_error(trained):
    data_path, artifact_dir, _ = trained
    bundle = load_bundle(artifact_dir / "delay_model.joblib")
    frame = load_and_prepare_data(data_path)[FEATURES].drop(columns=["shipping_cost", "supplier"])
    with pytest.raises(ValueError, match="missing required columns: supplier, shipping_cost"):
        predict(bundle, frame)


def test_risk_level_threshold_boundaries():
    assert _risk_level(0.0) == "low"
    assert _risk_level(LOW_RISK_THRESHOLD - 1e-9) == "low"
    assert _risk_level(LOW_RISK_THRESHOLD) == "medium"
    assert _risk_level(HIGH_RISK_THRESHOLD - 1e-9) == "medium"
    assert _risk_level(HIGH_RISK_THRESHOLD) == "high"
    assert _risk_level(1.0) == "high"


def test_actions_and_baseline():
    assert set(ACTIONS) == ACTION_KEYS
    assert ACTIONS["air_freight"].cost(100000) == pytest.approx(15000)
    assert ACTIONS["secondary_supplier"].cost(100000) == pytest.approx(10000)
    assert ACTIONS["delay_launch"].cost(100000) == 0
    assert baseline_cost(14, 1.0, Constraints()) == pytest.approx(35000)
    assert baseline_cost(10, 0.5, Constraints(daily_delay_penalty=1000)) == pytest.approx(5000)


def test_microchip_use_case_recommends_air_freight():
    options = prescribe(14, 1.0, Constraints())
    assert 1 <= len(options) <= 3
    best = options[0]
    assert set(best) == OPTION_KEYS
    assert [a["key"] for a in best["actions"]] == ["air_freight"]
    assert best["action_cost"] == pytest.approx(15000)
    assert "$15,000" in best["rationale"]
    assert best["total_cost"] < baseline_cost(14, 1.0, Constraints())


def test_options_are_distinct_and_ranked():
    options = prescribe(10, 0.8, Constraints(budget=25000, max_delay_days=8))
    assert 1 <= len(options) <= 3
    assert [o["rank"] for o in options] == list(range(1, len(options) + 1))
    totals = [o["total_cost"] for o in options]
    assert totals == sorted(totals)
    mixes = [frozenset(a["key"] for a in o["actions"]) for o in options]
    assert len(set(mixes)) == len(mixes)
    for option in options:
        assert option["label"] and option["rationale"]
        assert option["within_budget"] is True
        assert 1 <= len(option["actions"]) <= 2
        assert sum(a["share"] for a in option["actions"]) == pytest.approx(1.0, abs=1e-3)
        assert option["total_cost"] == pytest.approx(option["action_cost"] + option["delay_penalty_cost"], abs=0.01)
        for action in option["actions"]:
            assert action["key"] in ACTION_KEYS
            assert action["share"] <= ACTIONS[action["key"]].capacity + 1e-6


def test_optimization_audit_never_violates_constraints():
    """Randomised property test: hard budget and delay cap hold in every scenario."""
    rng = np.random.default_rng(2024)
    produced = 0
    for _ in range(200):
        delay = float(rng.uniform(0, 30))
        probability = float(rng.uniform(0, 1))
        budget = float(rng.choice([0.0, 0.01, 1.0, 500.0, 1199.99, rng.uniform(0, 5000), rng.uniform(0, 40000)]))
        constraints = Constraints(
            budget=budget,
            max_delay_days=float(rng.uniform(0, 15)),
            daily_delay_penalty=float(rng.uniform(100, 6000)),
            order_value=float(rng.uniform(5000, 500000)),
        )
        calibration = {key: float(rng.uniform(0.6, 1.8)) for key in ACTION_KEYS if rng.random() < 0.5}
        options = prescribe(delay, probability, constraints, calibration)
        assert len(options) <= 3
        produced += len(options)
        for option in options:
            assert option["action_cost"] <= constraints.budget
            assert option["action_cost"] >= 0
            assert option["expected_delay_days"] <= constraints.max_delay_days
            assert option["within_budget"] is True
        mixes = [frozenset(a["key"] for a in o["actions"]) for o in options]
        assert len(set(mixes)) == len(mixes)
    assert produced > 0


def test_calibration_makes_air_freight_costlier_and_less_preferred():
    base = prescribe(14, 1.0, Constraints())
    calibrated = prescribe(14, 1.0, Constraints(), calibration={"air_freight": 1.5})

    def air_only(options):
        return [o for o in options if [a["key"] for a in o["actions"]] == ["air_freight"]]

    assert base[0]["actions"][0]["key"] == "air_freight"
    assert calibrated[0]["actions"] != base[0]["actions"]
    for option in air_only(calibrated):
        assert option["action_cost"] > 15000
    air_share = lambda options: sum(a["share"] for a in options[0]["actions"] if a["key"] == "air_freight")
    assert air_share(calibrated) < air_share(base)


def test_infeasible_constraints_return_empty():
    assert prescribe(20, 1.0, Constraints(budget=0, max_delay_days=1)) == []
    assert prescribe(14, 1.0, Constraints(budget=100, max_delay_days=0.5)) == []


def test_zero_delay_prefers_doing_nothing():
    options = prescribe(0, 0.9, Constraints(budget=0))
    assert options and options[0]["actions"][0]["key"] == "delay_launch"
    assert options[0]["total_cost"] == 0
