"""Closed loop: outcome evaluation, cost calibration, decision ROI and retraining.

Flow:  decision (pending) -> outcome (simulated or entered manually) -> written back
to ``decisions`` -> per-action cost multipliers updated with an EMA -> realised
shipment stored as a ``feedback`` row -> retrain when the delay MAE drifts or
enough new feedback accumulated -> new ``model_runs`` row.

CLI: ``python -m backend.closed_loop`` evaluates every pending decision (force)
against the default database.
"""

from __future__ import annotations

import random
import shutil
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend import db
from ml.data import shipment_features

ALPHA = 0.3
MAE_THRESHOLD_DAYS = 2.0
FEEDBACK_THRESHOLD = 10
EVALUATION_HORIZON = timedelta(minutes=5)
NO_COST_ACTIONS = {"delay_launch"}

# Hidden "true" cost multipliers of the outcome simulator (unknown to the optimizer).
TRUE_COST_MULTIPLIERS = {
    "air_freight": 1.2,
    "secondary_supplier": 1.05,
    "split_shipment": 1.1,
    "expedite_customs": 0.95,
    "delay_launch": 1.0,
}

_retrain_lock = threading.Lock()


# --------------------------------------------------------------------------- helpers


def _base_costs(decision: dict, prescription: dict | None) -> dict[str, float]:
    """Uncalibrated (multiplier 1.0) estimated cost per action for this decision.

    The optimizer's ``action_cost`` = sum(cost_i * calib_i * share_i), i.e. it already
    includes the multipliers in force when the prescription was made. The calibration
    ratio is measured against the uncalibrated ``cost_i * share_i`` so the EMA converges
    to the true multiplier rather than to a ratio of ratios.
    """
    from ml.optimizer import ACTIONS

    constraints = (prescription or {}).get("constraints", {})
    calibration_used = (prescription or {}).get("calibration", {})
    order_value = float(constraints.get("order_value", 100000.0))
    base: dict[str, float] = {}
    for action in decision["actions"]:
        key = action.get("key")
        share = float(action.get("share", 0.0) or 0.0)
        if key in NO_COST_ACTIONS or share <= 0:
            continue
        if key in ACTIONS:
            cost = ACTIONS[key].cost(order_value) * share
        else:  # unknown action: allocate the estimate by share, divide out calibration
            cost = float(decision["estimated_cost"]) * share / float(calibration_used.get(key, 1.0) or 1.0)
        if cost > 0:
            base[key] = base.get(key, 0.0) + cost
    return base


def simulate_outcome(decision: dict, prescription: dict | None) -> tuple[float, float, dict[str, float]]:
    """Deterministic outcome simulator seeded by the decision id.

    Returns (actual_cost, actual_delay_days, {action_key: actual/base ratio}).
    """
    rng = random.Random(int(decision["decision_id"]) * 7919 + 17)
    actual_cost = 0.0
    ratios: dict[str, float] = {}
    for key, base in _base_costs(decision, prescription).items():
        ratio = TRUE_COST_MULTIPLIERS.get(key, 1.0) * (1.0 + rng.gauss(0.0, 0.04))
        ratio = max(ratio, 0.1)
        actual_cost += base * ratio
        ratios[key] = ratio
    expected = float(decision["expected_delay_days"])
    sigma = 0.5 + 0.15 * expected
    actual_delay = max(0.0, expected + rng.gauss(0.0, sigma))
    return round(actual_cost, 2), round(actual_delay, 2), ratios


def _update_calibration(conn: sqlite3.Connection, ratios: dict[str, float]) -> None:
    current = db.get_calibration(conn)
    for key, ratio in ratios.items():
        state = current.get(key, {"multiplier": 1.0, "observations": 0})
        new = (1 - ALPHA) * float(state["multiplier"]) + ALPHA * float(ratio)
        db.set_calibration(conn, key, round(new, 6), int(state["observations"]) + 1)


def apply_outcome(
    conn: sqlite3.Connection,
    decision: dict,
    *,
    actual_cost: float,
    actual_delay_days: float,
    ratios: dict[str, float],
    source: str,
) -> dict:
    """Write an outcome back, update calibration and store a feedback row. Commits."""
    penalty = float(decision.get("daily_delay_penalty") or 0.0)
    realized = round(float(actual_cost) + float(actual_delay_days) * penalty, 2)
    savings = round(float(decision["baseline_cost"]) - realized, 2)
    estimated = float(decision["estimated_cost"])
    cost_error_pct = round((actual_cost - estimated) / estimated * 100.0, 2) if estimated > 0 else None
    db.write_outcome(
        conn,
        decision["decision_id"],
        actual_cost=float(actual_cost),
        actual_delay_days=float(actual_delay_days),
        realized_total_cost=realized,
        cost_error_pct=cost_error_pct,
        savings=savings,
        source=source,
    )
    _update_calibration(conn, ratios)

    shipment = db.get_shipment(conn, decision["shipment_id"])
    if shipment is not None:
        features = shipment_features(shipment).iloc[0].to_dict()
        # Natural (unmitigated) lateness = residual delay + days the actions bought back.
        natural_days = float(round(float(actual_delay_days) + float(decision.get("days_saved") or 0.0)))
        db.insert_feedback(
            conn,
            decision_id=decision["decision_id"],
            shipment_id=decision["shipment_id"],
            features=features,
            days_late=max(natural_days, 0.0),
        )
    conn.commit()
    return db.get_decision(conn, decision["decision_id"])


def record_manual_outcome(
    conn: sqlite3.Connection, decision_id: int, actual_cost: float, actual_delay_days: float
) -> dict | None:
    """Manual outcome entry. Returns the updated record, or None if the decision is unknown."""
    decision = db.get_decision(conn, decision_id)
    if decision is None:
        return None
    prescription = db.get_prescription(conn, decision["prescription_id"])
    base = _base_costs(decision, prescription)
    total_base = sum(base.values())
    ratios = {key: float(actual_cost) / total_base for key in base} if total_base > 0 else {}
    return apply_outcome(
        conn, decision, actual_cost=float(actual_cost), actual_delay_days=float(actual_delay_days),
        ratios=ratios, source="manual",
    )


# --------------------------------------------------------------------------- evaluation


def evaluate_pending(
    conn: sqlite3.Connection,
    *,
    force: bool = False,
    horizon: timedelta = EVALUATION_HORIZON,
    now: datetime | None = None,
) -> list[dict]:
    """Simulate outcomes for pending decisions older than ``horizon`` (all if ``force``)."""
    now = now or datetime.now(timezone.utc)
    cutoff = None if force else (now - horizon).isoformat(timespec="seconds")
    evaluated = []
    for decision in db.pending_decisions(conn, created_before=cutoff):
        prescription = db.get_prescription(conn, decision["prescription_id"])
        actual_cost, actual_delay, ratios = simulate_outcome(decision, prescription)
        record = apply_outcome(
            conn, decision, actual_cost=actual_cost, actual_delay_days=actual_delay,
            ratios=ratios, source="simulated",
        )
        evaluated.append(record)
    return evaluated


def retrain_reason(
    conn: sqlite3.Connection,
    evaluated: list[dict],
    *,
    mae_threshold: float = MAE_THRESHOLD_DAYS,
    feedback_threshold: int = FEEDBACK_THRESHOLD,
) -> str | None:
    if evaluated:
        mae = sum(abs(d["actual_delay_days"] - d["expected_delay_days"]) for d in evaluated) / len(evaluated)
        if mae > mae_threshold:
            return f"delay MAE {mae:.2f} days > {mae_threshold:.1f} on {len(evaluated)} new outcomes"
    new_feedback = db.feedback_since_last_run(conn)
    if new_feedback >= feedback_threshold:
        return f"{new_feedback} new feedback rows since last training run (>= {feedback_threshold})"
    return None


def retrain(conn: sqlite3.Connection, data_path: Path, model_path: Path, trigger: str) -> dict:
    """Retrain on the base data + all feedback rows, record a model run, return metrics."""
    from ml.train_model import train_model  # heavy import, only when needed

    model_path = Path(model_path)
    artifact_dir = model_path.parent
    with _retrain_lock:
        watermark = db.max_feedback_id(conn)
        feedback = db.feedback_frame(conn)
        metrics = train_model(
            Path(data_path), artifact_dir,
            extra_data=feedback if not feedback.empty else None,
            trigger=trigger,
        )
        produced = artifact_dir / "delay_model.joblib"
        if produced.resolve() != model_path.resolve() and produced.exists():
            shutil.copyfile(produced, model_path)
        metrics = db.to_jsonable(metrics)
        db.record_model_run(conn, metrics, watermark)
    return metrics


def run_closed_loop(
    conn: sqlite3.Connection,
    *,
    data_path: Path,
    model_path: Path,
    force: bool = False,
    now: datetime | None = None,
) -> dict:
    """Evaluate pending decisions and retrain if the trigger fires (contract response)."""
    evaluated = evaluate_pending(conn, force=force, now=now)
    reason = retrain_reason(conn, evaluated)
    metrics = None
    if reason:
        metrics = retrain(conn, data_path, model_path, trigger="closed_loop")
    return {
        "evaluated": len(evaluated),
        "calibration": db.calibration_multipliers(conn),
        "retrained": metrics is not None,
        "retrain_reason": reason,
        "metrics": metrics,
    }


# --------------------------------------------------------------------------- analytics


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def roi_analytics(conn: sqlite3.Connection, action_labels: dict[str, str]) -> dict:
    decisions = sorted(db.list_decisions(conn), key=lambda d: d["decision_id"])
    evaluated = [d for d in decisions if d["status"] == "evaluated"]
    positives = [d for d in evaluated if d["positive_outcome"]]
    followed = [d for d in evaluated if d["followed_recommendation"]]
    overrides = [d for d in evaluated if not d["followed_recommendation"]]
    rois = [d["savings"] / d["realized_total_cost"] for d in evaluated if d["realized_total_cost"]]
    calibration = db.get_calibration(conn)

    by_action = []
    keys = list(action_labels) + [k for k in calibration if k not in action_labels]
    for key in keys:
        involved = [d for d in decisions if any(a.get("key") == key for a in d["actions"])]
        errors = [
            d["cost_error_pct"] for d in involved
            if d["status"] == "evaluated" and d["cost_error_pct"] is not None
        ]
        by_action.append({
            "key": key,
            "label": action_labels.get(key, key),
            "decisions": len(involved),
            "avg_cost_error_pct": round(sum(errors) / len(errors), 2) if errors else None,
            "multiplier": calibration.get(key, {}).get("multiplier", 1.0),
        })

    return {
        "total_decisions": len(decisions),
        "evaluated": len(evaluated),
        "pending": len(decisions) - len(evaluated),
        "positive_outcomes": len(positives),
        "positive_rate": _rate(len(positives), len(evaluated)),
        "total_savings": round(sum(d["savings"] for d in evaluated), 2),
        "avg_roi": round(sum(rois) / len(rois), 4) if rois else 0.0,
        "recommendation_follow_rate": _rate(
            sum(1 for d in decisions if d["followed_recommendation"]), len(decisions)
        ),
        "ai_recommended_positive_rate": _rate(sum(1 for d in followed if d["positive_outcome"]), len(followed)),
        "override_positive_rate": _rate(sum(1 for d in overrides if d["positive_outcome"]), len(overrides)),
        "by_action": by_action,
        "timeline": [
            {
                "decision_id": d["decision_id"],
                "created_at": d["created_at"],
                "estimated_total_cost": d["estimated_total_cost"],
                "realized_total_cost": d["realized_total_cost"],
                "savings": d["savings"],
            }
            for d in evaluated
        ],
    }


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    import argparse

    from backend.main import DATABASE_PATH, DATA_PATH, MODEL_PATH

    parser = argparse.ArgumentParser(description="Evaluate pending decisions and retrain if the trigger fires.")
    parser.add_argument(
        "--no-force",
        dest="force",
        action="store_false",
        help=f"only evaluate decisions older than the evaluation horizon ({EVALUATION_HORIZON})",
    )
    parser.add_argument("--db", type=Path, default=DATABASE_PATH, help="SQLite database path")
    args = parser.parse_args(argv)

    conn = db.connect(args.db)
    try:
        db.init_db(conn)
        db.seed_shipments(conn, DATA_PATH)
        result = run_closed_loop(conn, data_path=DATA_PATH, model_path=MODEL_PATH, force=args.force)
    finally:
        conn.close()
    print(f"Evaluated {result['evaluated']} pending decision(s)")
    for key, multiplier in result["calibration"].items():
        print(f"  {key:<20} multiplier {multiplier:.3f}")
    if result["retrained"]:
        print(f"Retrained: {result['retrain_reason']}")
        print(f"  new version {result['metrics'].get('version')}  f1={result['metrics'].get('f1')}")
    else:
        print("No retrain triggered")


if __name__ == "__main__":
    main()
