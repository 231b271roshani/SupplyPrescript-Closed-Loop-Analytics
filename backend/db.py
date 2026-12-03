"""SQLite operational database: the write-back store for SupplyPrescript.

Every helper takes an open ``sqlite3.Connection`` and uses parameterised SQL.
Connections are opened per request (see ``connect``) so the module is safe to
use from FastAPI worker threads.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ml.data import FEATURES, RAW_COLUMNS

SHIPMENT_COLUMNS = RAW_COLUMNS

SCHEMA = """
CREATE TABLE IF NOT EXISTS shipments (
    shipment_id TEXT PRIMARY KEY,
    supplier TEXT NOT NULL,
    product TEXT NOT NULL,
    order_date TEXT NOT NULL,
    promised_delivery_date TEXT NOT NULL,
    actual_delivery_date TEXT,
    shipping_method TEXT NOT NULL,
    shipping_cost REAL NOT NULL,
    weather_disruption INTEGER NOT NULL,
    port_congestion INTEGER NOT NULL,
    supplier_disruption INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS prescriptions (
    prescription_id INTEGER PRIMARY KEY AUTOINCREMENT,
    shipment_id TEXT NOT NULL REFERENCES shipments(shipment_id),
    created_at TEXT NOT NULL,
    model_version TEXT,
    constraints_json TEXT NOT NULL,
    prediction_json TEXT NOT NULL,
    calibration_json TEXT NOT NULL,
    baseline_cost REAL NOT NULL,
    options_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prescription_id INTEGER NOT NULL REFERENCES prescriptions(prescription_id),
    shipment_id TEXT NOT NULL REFERENCES shipments(shipment_id),
    option_rank INTEGER NOT NULL,
    label TEXT NOT NULL,
    actions_json TEXT NOT NULL,
    estimated_cost REAL NOT NULL,
    expected_delay_days REAL NOT NULL,
    days_saved REAL NOT NULL DEFAULT 0,
    estimated_total_cost REAL NOT NULL,
    baseline_cost REAL NOT NULL,
    daily_delay_penalty REAL NOT NULL,
    followed_recommendation INTEGER NOT NULL,
    decided_by TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    -- outcome columns (NULL while pending)
    actual_cost REAL,
    actual_delay_days REAL,
    realized_total_cost REAL,
    cost_error_pct REAL,
    savings REAL,
    positive_outcome INTEGER,
    outcome_source TEXT,
    evaluated_at TEXT
);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER REFERENCES decisions(decision_id),
    shipment_id TEXT NOT NULL,
    supplier TEXT NOT NULL,
    product TEXT NOT NULL,
    shipping_method TEXT NOT NULL,
    planned_lead_days INTEGER NOT NULL,
    shipping_cost REAL NOT NULL,
    weather_disruption INTEGER NOT NULL,
    port_congestion INTEGER NOT NULL,
    supplier_disruption INTEGER NOT NULL,
    days_late REAL NOT NULL,
    is_delayed INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calibration (
    action_key TEXT PRIMARY KEY,
    multiplier REAL NOT NULL DEFAULT 1.0,
    observations INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT,
    trained_at TEXT,
    trigger TEXT,
    accuracy REAL,
    f1 REAL,
    roc_auc REAL,
    mae_days REAL,
    rows INTEGER,
    feedback_rows INTEGER,
    feedback_watermark INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_decisions_status ON decisions(status);
CREATE INDEX IF NOT EXISTS idx_prescriptions_shipment ON prescriptions(shipment_id);
CREATE INDEX IF NOT EXISTS idx_decisions_prescription ON decisions(prescription_id);
CREATE INDEX IF NOT EXISTS idx_decisions_shipment ON decisions(shipment_id);
CREATE INDEX IF NOT EXISTS idx_feedback_decision ON feedback(decision_id);
CREATE INDEX IF NOT EXISTS idx_shipments_supplier ON shipments(supplier COLLATE NOCASE);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(database_path: Path) -> sqlite3.Connection:
    """Open a connection usable from any thread (one connection per request)."""
    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(database_path, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection, action_keys: Iterable[str] = ()) -> None:
    conn.executescript(SCHEMA)
    for key in action_keys:
        conn.execute(
            "INSERT OR IGNORE INTO calibration (action_key, multiplier, observations, updated_at)"
            " VALUES (?, 1.0, 0, ?)",
            (key, utcnow()),
        )
    conn.commit()


# --------------------------------------------------------------------------- shipments


def seed_shipments(conn: sqlite3.Connection, csv_path: Path) -> int:
    """Load shipments from the CSV if the table is empty. Returns rows inserted."""
    (count,) = conn.execute("SELECT COUNT(*) FROM shipments").fetchone()
    if count or not Path(csv_path).exists():
        return 0
    frame = pd.read_csv(csv_path)
    missing = sorted(set(SHIPMENT_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Shipment CSV is missing columns: {', '.join(missing)}")
    frame = frame[SHIPMENT_COLUMNS].drop_duplicates(subset=["shipment_id"]).dropna(
        subset=[c for c in SHIPMENT_COLUMNS if c != "actual_delivery_date"]
    )
    rows = [
        (
            str(r.shipment_id), str(r.supplier), str(r.product), str(r.order_date),
            str(r.promised_delivery_date),
            None if pd.isna(r.actual_delivery_date) else str(r.actual_delivery_date),
            str(r.shipping_method), float(r.shipping_cost), int(r.weather_disruption),
            int(r.port_congestion), int(r.supplier_disruption),
        )
        for r in frame.itertuples(index=False)
    ]
    placeholders = ", ".join("?" for _ in SHIPMENT_COLUMNS)
    conn.executemany(
        f"INSERT OR IGNORE INTO shipments ({', '.join(SHIPMENT_COLUMNS)}) VALUES ({placeholders})",
        rows,
    )
    conn.commit()
    return len(rows)


def _shipment_filter(supplier: str | None, shipping_method: str | None) -> tuple[str, list]:
    clauses, params = [], []
    if supplier:
        clauses.append("supplier = ? COLLATE NOCASE")
        params.append(supplier)
    if shipping_method:
        clauses.append("shipping_method = ? COLLATE NOCASE")
        params.append(shipping_method)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def list_shipments(
    conn: sqlite3.Connection,
    limit: int = 50,
    offset: int = 0,
    supplier: str | None = None,
    shipping_method: str | None = None,
) -> list[dict]:
    where, params = _shipment_filter(supplier, shipping_method)
    rows = conn.execute(
        f"SELECT * FROM shipments{where} ORDER BY shipment_id LIMIT ? OFFSET ?", (*params, limit, offset)
    ).fetchall()
    return [dict(r) for r in rows]


def count_shipments(
    conn: sqlite3.Connection, supplier: str | None = None, shipping_method: str | None = None
) -> int:
    where, params = _shipment_filter(supplier, shipping_method)
    (count,) = conn.execute(f"SELECT COUNT(*) FROM shipments{where}", params).fetchone()
    return int(count)


def get_shipment(conn: sqlite3.Connection, shipment_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM shipments WHERE shipment_id = ?", (shipment_id,)).fetchone()
    return dict(row) if row else None


# --------------------------------------------------------------------------- prescriptions


def insert_prescription(
    conn: sqlite3.Connection,
    *,
    shipment_id: str,
    model_version: str | None,
    constraints: dict,
    prediction: dict,
    calibration: dict,
    baseline_cost: float,
    options: list[dict],
) -> int:
    cur = conn.execute(
        "INSERT INTO prescriptions (shipment_id, created_at, model_version, constraints_json,"
        " prediction_json, calibration_json, baseline_cost, options_json)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            shipment_id, utcnow(), model_version, json.dumps(constraints), json.dumps(prediction),
            json.dumps(calibration), float(baseline_cost), json.dumps(options),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_prescription(conn: sqlite3.Connection, prescription_id: int) -> dict | None:
    row = conn.execute(
        "SELECT * FROM prescriptions WHERE prescription_id = ?", (prescription_id,)
    ).fetchone()
    if not row:
        return None
    record = dict(row)
    for name in ("constraints", "prediction", "calibration", "options"):
        record[name] = json.loads(record.pop(f"{name}_json"))
    return record


# --------------------------------------------------------------------------- decisions

DECISION_FIELDS = [
    "decision_id", "prescription_id", "shipment_id", "option_rank", "label", "actions",
    "estimated_cost", "expected_delay_days", "estimated_total_cost", "baseline_cost",
    "followed_recommendation", "decided_by", "status", "created_at", "actual_cost",
    "actual_delay_days", "realized_total_cost", "cost_error_pct", "savings",
    "positive_outcome", "evaluated_at",
]


def _decision_record(row: sqlite3.Row) -> dict:
    raw = dict(row)
    raw["actions"] = json.loads(raw.pop("actions_json"))
    raw["followed_recommendation"] = bool(raw["followed_recommendation"])
    if raw["positive_outcome"] is not None:
        raw["positive_outcome"] = bool(raw["positive_outcome"])
    record = {field: raw.get(field) for field in DECISION_FIELDS}
    # extra, non-contract fields that are still handy for clients
    record["days_saved"] = raw.get("days_saved")
    record["daily_delay_penalty"] = raw.get("daily_delay_penalty")
    record["outcome_source"] = raw.get("outcome_source")
    return record


def insert_decision(
    conn: sqlite3.Connection,
    *,
    prescription: dict,
    option: dict,
    decided_by: str | None,
) -> int:
    """Write-back: INSERT the decision the user executed."""
    cur = conn.execute(
        "INSERT INTO decisions (prescription_id, shipment_id, option_rank, label, actions_json,"
        " estimated_cost, expected_delay_days, days_saved, estimated_total_cost, baseline_cost,"
        " daily_delay_penalty, followed_recommendation, decided_by, status, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
        (
            prescription["prescription_id"],
            prescription["shipment_id"],
            int(option["rank"]),
            option["label"],
            json.dumps(option.get("actions", [])),
            float(option["action_cost"]),
            float(option["expected_delay_days"]),
            float(option.get("days_saved", 0.0)),
            float(option["total_cost"]),
            float(prescription["baseline_cost"]),
            float(prescription["constraints"]["daily_delay_penalty"]),
            1 if int(option["rank"]) == 1 else 0,
            decided_by,
            utcnow(),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_decision(conn: sqlite3.Connection, decision_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)).fetchone()
    return _decision_record(row) if row else None


def list_decisions(conn: sqlite3.Connection, status: str | None = None) -> list[dict]:
    """All decisions, newest first; optionally only those with the given ``status``."""
    if status is None:
        rows = conn.execute("SELECT * FROM decisions ORDER BY created_at DESC, decision_id DESC").fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM decisions WHERE status = ? ORDER BY created_at DESC, decision_id DESC", (status,)
        ).fetchall()
    return [_decision_record(r) for r in rows]


def pending_decisions(conn: sqlite3.Connection, created_before: str | None = None) -> list[dict]:
    if created_before is None:
        rows = conn.execute(
            "SELECT * FROM decisions WHERE status = 'pending' ORDER BY decision_id"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM decisions WHERE status = 'pending' AND created_at <= ? ORDER BY decision_id",
            (created_before,),
        ).fetchall()
    return [_decision_record(r) for r in rows]


def write_outcome(
    conn: sqlite3.Connection,
    decision_id: int,
    *,
    actual_cost: float,
    actual_delay_days: float,
    realized_total_cost: float,
    cost_error_pct: float | None,
    savings: float,
    source: str,
) -> None:
    conn.execute(
        "UPDATE decisions SET status = 'evaluated', actual_cost = ?, actual_delay_days = ?,"
        " realized_total_cost = ?, cost_error_pct = ?, savings = ?, positive_outcome = ?,"
        " outcome_source = ?, evaluated_at = ? WHERE decision_id = ?",
        (
            actual_cost, actual_delay_days, realized_total_cost, cost_error_pct, savings,
            1 if savings > 0 else 0, source, utcnow(), decision_id,
        ),
    )


# --------------------------------------------------------------------------- calibration


def get_calibration(conn: sqlite3.Connection) -> dict[str, dict]:
    rows = conn.execute("SELECT * FROM calibration ORDER BY action_key").fetchall()
    return {r["action_key"]: {"multiplier": r["multiplier"], "observations": r["observations"]} for r in rows}


def calibration_multipliers(conn: sqlite3.Connection) -> dict[str, float]:
    return {key: value["multiplier"] for key, value in get_calibration(conn).items()}


def set_calibration(conn: sqlite3.Connection, action_key: str, multiplier: float, observations: int) -> None:
    conn.execute(
        "INSERT INTO calibration (action_key, multiplier, observations, updated_at) VALUES (?, ?, ?, ?)"
        " ON CONFLICT(action_key) DO UPDATE SET multiplier = excluded.multiplier,"
        " observations = excluded.observations, updated_at = excluded.updated_at",
        (action_key, float(multiplier), int(observations), utcnow()),
    )


# --------------------------------------------------------------------------- feedback

FEEDBACK_COLUMNS = FEATURES + ["days_late", "is_delayed"]


def insert_feedback(
    conn: sqlite3.Connection,
    *,
    decision_id: int | None,
    shipment_id: str,
    features: dict,
    days_late: float,
) -> int:
    cur = conn.execute(
        "INSERT INTO feedback (decision_id, shipment_id, supplier, product, shipping_method,"
        " planned_lead_days, shipping_cost, weather_disruption, port_congestion,"
        " supplier_disruption, days_late, is_delayed, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            decision_id, shipment_id, features["supplier"], features["product"],
            features["shipping_method"], int(features["planned_lead_days"]),
            float(features["shipping_cost"]), int(features["weather_disruption"]),
            int(features["port_congestion"]), int(features["supplier_disruption"]),
            float(days_late), 1 if days_late > 0 else 0, utcnow(),
        ),
    )
    return int(cur.lastrowid)


def feedback_frame(conn: sqlite3.Connection) -> pd.DataFrame:
    """All feedback rows as a training frame (columns = FEATURES + days_late + is_delayed)."""
    rows = conn.execute(
        f"SELECT {', '.join(FEEDBACK_COLUMNS)} FROM feedback ORDER BY feedback_id"
    ).fetchall()
    return pd.DataFrame([dict(r) for r in rows], columns=FEEDBACK_COLUMNS)


def max_feedback_id(conn: sqlite3.Connection) -> int:
    (value,) = conn.execute("SELECT COALESCE(MAX(feedback_id), 0) FROM feedback").fetchone()
    return int(value)


def feedback_since_last_run(conn: sqlite3.Connection) -> int:
    (watermark,) = conn.execute(
        "SELECT COALESCE(MAX(feedback_watermark), 0) FROM model_runs"
    ).fetchone()
    (count,) = conn.execute(
        "SELECT COUNT(*) FROM feedback WHERE feedback_id > ?", (watermark,)
    ).fetchone()
    return int(count)


# --------------------------------------------------------------------------- model runs


def record_model_run(conn: sqlite3.Connection, metrics: dict, feedback_watermark: int) -> int:
    cur = conn.execute(
        "INSERT INTO model_runs (version, trained_at, trigger, accuracy, f1, roc_auc, mae_days,"
        " rows, feedback_rows, feedback_watermark, metrics_json)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            metrics.get("version"), metrics.get("trained_at") or utcnow(), metrics.get("trigger"),
            metrics.get("accuracy"), metrics.get("f1"), metrics.get("roc_auc"),
            metrics.get("mae_days"), metrics.get("rows"), metrics.get("feedback_rows", 0),
            int(feedback_watermark), json.dumps(metrics, default=str),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_model_runs(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT version, trained_at, trigger, accuracy, f1, roc_auc, mae_days, rows, feedback_rows"
        " FROM model_runs ORDER BY run_id DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def count_model_runs(conn: sqlite3.Connection) -> int:
    (count,) = conn.execute("SELECT COUNT(*) FROM model_runs").fetchone()
    return int(count)


def to_jsonable(value: Any) -> Any:
    """Convert numpy scalars etc. into plain Python for JSON storage."""
    return json.loads(json.dumps(value, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
