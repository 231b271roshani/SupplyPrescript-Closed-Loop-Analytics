# SupplyPrescript — Module & API Contract

Repo root: `SupplyPrescript-Closed-Loop-Analytics/`. Python 3.12, venv at `.venv`
(`.venv\Scripts\python.exe`). Run everything from the repo root (`python -m ...`).
Tests: `.venv\Scripts\python.exe -m pytest -q`.

## Layout

```
ml/data.py          (exists) sample data generator + cleaning + shipment_features(record)
ml/train_model.py   XGBoost classifier (P(delay)) + XGBoost regressor (delay days)
ml/predict.py       load_bundle / predict helpers
ml/optimizer.py     SciPy MILP prescriptive solver (top-3 plans, hard budget)
backend/db.py       SQLite operational database (write-back store)
backend/closed_loop.py  outcome evaluation, cost calibration, retrain trigger
backend/main.py     FastAPI app factory create_app(...)
frontend/           Next.js operational dashboard (talks to the API on :8001)
tests/              pytest suite
```

## ml/train_model.py

```python
train_model(data_path: Path = DATA_PATH, artifact_dir: Path = ARTIFACT_DIR,
            extra_data: pd.DataFrame | None = None, trigger: str = "manual") -> dict
```
- `extra_data`: optional prepared rows (columns = `FEATURES + ["days_late", "is_delayed"]`)
  from closed-loop feedback; concatenated to the training split only.
- Saves `artifact_dir/delay_model.joblib` = dict bundle
  `{"classifier": Pipeline, "regressor": Pipeline, "features": FEATURES, "version": str, "metrics": dict}`
  and `artifact_dir/metrics.json` (= returned metrics).
- Metrics dict keys: `model` ("XGBoostClassifier"), `regressor` ("XGBoostRegressor"), `version`,
  `trigger`, `trained_at` (ISO), `random_state`, `rows`, `train_rows`, `test_rows`, `feedback_rows`,
  `delayed_shipments`, `delay_rate`, `accuracy`, `precision`, `recall`, `f1`, `roc_auc`,
  `mae_days` (regressor MAE on delayed test rows, days).
- Regressor is trained on delayed rows only (predicts days late *given* a delay).
- `python -m ml.train_model` trains on `data/sample_shipments.csv` and prints metrics.

## ml/predict.py

```python
load_bundle(path: Path) -> dict            # raises FileNotFoundError if missing
predict(bundle: dict, features: pd.DataFrame) -> list[dict]
# each: {"delay_probability": float 0..1, "is_delayed": bool (p>=0.5),
#        "predicted_delay_days": float >=0 (days late if delayed),
#        "expected_delay_days": float = p * predicted_delay_days,
#        "risk_level": "low" | "medium" | "high"}   # p<0.35 low, <0.65 medium, else high
```

## ml/optimizer.py

Action keys (fixed): `air_freight`, `secondary_supplier`, `split_shipment`, `expedite_customs`,
`delay_launch`. `ACTIONS: dict[str, Action]` with `key, label, description` and cost / days-saved /
capacity parameters. `delay_launch` = accept the delay (zero spend, no days saved, launch slips).

```python
@dataclass
class Constraints:
    budget: float = 20000.0            # HARD cap on action spend (USD)
    max_delay_days: float = 7.0        # max acceptable residual delay (days)
    daily_delay_penalty: float = 2500.0  # cost of each residual delay day (USD)
    order_value: float = 100000.0      # scales cost of premium sourcing

prescribe(predicted_delay_days: float, delay_probability: float, constraints: Constraints,
          calibration: dict[str, float] | None = None, top_k: int = 3) -> list[dict]
```
- `calibration`: action key -> cost multiplier learned by the closed loop (default 1.0).
- Each returned option:
  `{"rank": int, "label": str, "actions": [{"key","label","share"}], "action_cost": float,
    "expected_delay_days": float, "days_saved": float, "delay_penalty_cost": float,
    "total_cost": float, "within_budget": True, "rationale": str}`
- Options are distinct action mixes, ranked by `total_cost` ascending. Never returns an option
  whose `action_cost > budget`. Returns `[]` if nothing is feasible. Also exposes
  `baseline_cost(predicted_delay_days, delay_probability, constraints)` = cost of doing nothing.

## HTTP API (FastAPI, port 8001)

CORS allows `http://localhost:3000` and `http://127.0.0.1:3000` by default; set
`SUPPLYPRESCRIPT_CORS_ORIGINS` to a comma-separated list to override. Request bodies reject
unknown keys (**422**).

`create_app(database_path: Path, data_path: Path, model_path: Path) -> FastAPI`
Module-level `app = create_app(defaults)` so `uvicorn backend.main:app --port 8001` works.
On startup: create tables, seed `shipments` from the CSV if empty. If the model file is missing,
prediction endpoints return **503** with detail containing `python -m ml.train_model`.
Unknown shipment / decision -> **404**. Recording a second outcome for a decision -> **409**.

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/` | – | small HTML page containing the text "Shipment delay lookup" |
| GET | `/api/health` | – | `{"status":"ok","model_loaded":bool,"model_version":str\|null,"shipments":int,"pending_decisions":int}` |
| GET | `/api/shipments?limit=50&offset=0` | – | list of shipment rows ordered by `shipment_id`, each with prediction fields (`delay_probability`, `predicted_delay_days`, `risk_level`; null if no model). Optional filters: `supplier`, `shipping_method` (case-insensitive), `risk_level` (`low`\|`medium`\|`high`, applied to the page after scoring). Header `X-Total-Count` = rows matching `supplier`/`shipping_method`. |
| GET | `/api/actions` | – | mitigation catalogue: `[{"key","label","description","fixed_cost","order_value_rate","delay_reduction","flat_days_saved","capacity","cost_multiplier"}]` |
| GET | `/api/shipments/{id}` | – | shipment row + `delay_probability`, `is_delayed`, `predicted_delay_days`, `expected_delay_days`, `risk_level` |
| POST | `/api/predict` | raw shipment fields (supplier, product, shipping_method, order_date, promised_delivery_date, shipping_cost, weather_disruption, port_congestion, supplier_disruption) | prediction dict |
| POST | `/api/shipments/{id}/prescriptions` | `{"budget","max_delay_days","daily_delay_penalty","order_value"}` (all optional) | `{"prescription_id":int,"shipment_id","prediction":{...},"constraints":{...},"baseline_cost":float,"options":[option,...]}` (stored in DB) |
| POST | `/api/decisions` | `{"prescription_id":int,"option_rank":int,"decided_by":str?}` | **201** decision record (INSERT write-back) |
| GET | `/api/decisions?status=` | – | list of decision records, newest first; optional `status` = `pending`\|`evaluated` |
| GET | `/api/decisions/{id}` | – | one decision record |
| POST | `/api/decisions/{id}/outcome` | `{"actual_cost":float,"actual_delay_days":float}` | updated decision record (manual outcome entry); **409** if already evaluated |
| POST | `/api/closed-loop/evaluate` | `{"force":bool}` optional | `{"evaluated":int,"calibration":{key:mult},"retrained":bool,"retrain_reason":str\|null,"metrics":dict\|null}` |
| GET | `/api/analytics/roi` | – | see below |
| GET | `/api/calibration` | – | `{key: {"label","multiplier","observations"}}` |
| GET | `/api/model` | – | `{"version","metrics","runs":[{version,trained_at,trigger,accuracy,f1,roc_auc,mae_days,rows,feedback_rows}]}` |
| POST | `/api/model/retrain` | – | metrics dict |

Decision record:
```
{"decision_id","prescription_id","shipment_id","option_rank","label","actions":[...],
 "estimated_cost" (action_cost), "expected_delay_days","estimated_total_cost","baseline_cost",
 "followed_recommendation": rank==1, "decided_by","status":"pending"|"evaluated","created_at",
 "actual_cost","actual_delay_days","realized_total_cost","cost_error_pct","savings",
 "positive_outcome", "evaluated_at"}      # outcome fields null while pending
```
`realized_total_cost = actual_cost + actual_delay_days * daily_delay_penalty`;
`savings = baseline_cost - realized_total_cost`; `positive_outcome = savings > 0`.

ROI analytics:
```
{"total_decisions","evaluated","pending","positive_outcomes","positive_rate","total_savings",
 "avg_roi" (mean savings/realized_total_cost), "recommendation_follow_rate",
 "ai_recommended_positive_rate", "override_positive_rate",
 "by_action":[{"key","label","decisions","avg_cost_error_pct","multiplier"}],
 "timeline":[{"decision_id","created_at","estimated_total_cost","realized_total_cost","savings"}]}
```

## Closed loop (backend/closed_loop.py)

- `evaluate_pending(conn, ..., force=False)`: for each pending decision older than the
  evaluation horizon (or all if `force`), obtain the actual outcome — a deterministic simulator
  (seeded by decision id) whose hidden "true" cost multipliers differ from the estimates
  (e.g. air freight really costs ~1.2x: estimated $15k -> actual ~$18k) — write it back to the
  DB, then update per-action cost multipliers with an exponential moving average
  (`new = (1-alpha)*old + alpha*(actual/estimated)`, alpha=0.3).
- Realised shipments are also stored as feedback rows (features + actual days late).
- Retraining is triggered automatically when the delay-days MAE over newly evaluated decisions
  exceeds a threshold (default 2.0 days) or when >= 10 new feedback rows have accumulated
  since the last training run. Each run is recorded in `model_runs`.

## Implementation notes

- Calibration compares the actual cost with the *uncalibrated* catalogue estimate
  (`ACTIONS[k].cost(order_value) * share`), so the multiplier converges to the true ratio.
  Each prescription stores the calibration snapshot it was solved with. `delay_launch` is never calibrated.
- Without `force`, only decisions older than `EVALUATION_HORIZON` (5 minutes) are evaluated.
- `POST /api/decisions/{id}/outcome` (manual outcome) also updates calibration and stores a feedback row.
- Feedback `days_late` = unmitigated lateness (`actual residual delay + days_saved`), so mitigations do not bias training.
- An `option_rank` not present in the prescription returns **422**.
- Shipment responses omit `actual_delivery_date` (only known after the fact).
- Decision records additionally carry `days_saved`, `daily_delay_penalty`, `outcome_source` (`simulated` | `manual`).
