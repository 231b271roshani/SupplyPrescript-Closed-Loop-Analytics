# SupplyPrescript — Closed-Loop Prescriptive Analytics

> From *"What will happen?"* to *"What should we do?"* — and *"Did it work?"*

Predictive supply-chain analytics usually stop at a warning: *"this microchip shipment will be
14 days late."* The operator still has to work out what to do, and the dashboard never learns
whether that decision paid off.

**SupplyPrescript** closes the loop:

1. **Predict** – an XGBoost classifier estimates the probability of a delay and an XGBoost
   regressor estimates how many days late the shipment will be.
2. **Prescribe** – a SciPy mixed-integer linear program computes the **3 best alternative
   actions** (air freight, secondary supplier, split shipment, expedited customs, or accept the
   delay) under hard **budget**, **max-delay** and **capacity** constraints.
3. **Decide & write back** – the logistics manager clicks **Execute Decision** in the dashboard;
   the decision is `INSERT`ed into the operational database.
4. **Evaluate** – once the outcome is known, the system compares the predicted cost with the
   actual one (e.g. air freight was estimated at $15k but really cost $18k), records the
   **Decision ROI**, and adjusts the optimizer's cost weights.
5. **Learn** – the discrepancies automatically trigger **re-training** of the model on the
   realised outcomes.

```
 shipments ──► XGBoost (P(delay), days) ──► SciPy MILP solver ──► 3 options (cost vs speed)
     ▲                                          ▲                          │
     │                               calibrated cost weights        Execute Decision
     │                                          │                          ▼
  retrain ◄── feedback rows ◄── closed-loop evaluation ◄── outcomes ◄── decisions (write-back)
```

## Tech stack

| Layer | Technology |
|---|---|
| Predictive model | XGBoost (classifier + regressor), scikit-learn pipelines |
| Prescriptive solver | SciPy `milp` (mixed-integer linear programming) |
| Write-back API | FastAPI + SQLite operational database |
| Closed loop | Outcome evaluation, EMA cost calibration, automatic retraining |
| Operational dashboard | Next.js 16, React 19, Tailwind CSS v4 |
| Tests | pytest (ML engine, optimization audit, write-back, closed loop, API) |

## Project structure

```
ml/
  data.py             reproducible mock shipment data, cleaning, feature building
  train_model.py      trains classifier + regressor, saves the model bundle & metrics
  predict.py          loads the bundle and scores shipments
  optimizer.py        prescriptive MILP solver (top-3 plans, hard budget constraint)
backend/
  db.py               SQLite schema: shipments, prescriptions, decisions, feedback, calibration, model_runs
  closed_loop.py      outcome evaluation, cost calibration, ROI analytics, retrain trigger
  main.py             FastAPI application (REST API)
frontend/             Next.js operational dashboard
data/sample_shipments.csv   600 fictional historical shipments
docs/API.md           module & HTTP API contract
tests/                pytest suite
```

## Getting started

### 1. Backend

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt          # add -dev.txt for the test tools

python -m ml.train_model                        # train the model -> ml/artifacts/
uvicorn backend.main:app --port 8001 --reload   # start the API
```

- API docs (Swagger): http://127.0.0.1:8001/docs
- The SQLite database `data/supplyprescript.db` is created and seeded automatically on startup.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Dashboard: http://localhost:3000 (set `NEXT_PUBLIC_API_URL` in `frontend/.env.local` if the API
is not on `http://127.0.0.1:8001`).

### 3. Tests

```bash
pip install -r requirements-dev.txt   # pytest + httpx
python -m pytest -q
```

## Using the dashboard

1. **Risk Queue** – shipments ranked by predicted delay probability; pick a risky one.
2. **Prescriptions** – set the budget, maximum acceptable delay, daily delay penalty and order
   value, then generate the three optimal options. Each card shows action spend, residual delay,
   days saved and total cost against the "do nothing" baseline.
3. **Execute Decision** – writes the chosen option back to the database.
4. **Decision Log** – all decisions with estimated vs actual cost; enter real outcomes manually.
5. **Closed Loop / Decision ROI** – run the evaluation, watch the cost multipliers adapt,
   see how often the AI's recommendations produced positive outcomes, and inspect the model's
   retraining history.

The closed loop can also be run from the command line: `python -m backend.closed_loop`.

## API at a glance

Full contract in [`docs/API.md`](docs/API.md); interactive docs at `/docs` while the API runs.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | API/model status, shipment and pending-decision counts |
| `GET /api/shipments` | risk queue (filters: `supplier`, `shipping_method`, `risk_level`) |
| `POST /api/predict` | score an ad-hoc shipment |
| `GET /api/actions` | mitigation catalogue with current cost multipliers |
| `POST /api/shipments/{id}/prescriptions` | top-3 mitigation plans under the given constraints |
| `POST /api/decisions` | execute a plan (write-back `INSERT`) |
| `GET /api/decisions[?status=]`, `GET /api/decisions/{id}` | decision log |
| `POST /api/decisions/{id}/outcome` | enter a real outcome (once per decision) |
| `POST /api/closed-loop/evaluate` | evaluate outcomes, recalibrate, maybe retrain |
| `GET /api/analytics/roi`, `GET /api/calibration`, `GET /api/model` | closed-loop analytics |

## Week-wise plan coverage

| Week | ML & optimization engine | Operational UI & write-back |
|---|---|---|
| 1 | XGBoost delay classifier + delay-days regressor on mock historical data (`ml/train_model.py`) | Next.js app connected to the operational database via FastAPI |
| 2 | Budget / delay / capacity constraints, SciPy MILP generating the 3 best actions (`ml/optimizer.py`) | Prescription cards showing the cost-vs-speed trade-off |
| Mid review | **Optimization audit**: 200 randomised scenarios prove no option ever exceeds the hard budget (`tests/test_ml_engine.py`) | **Write-back check**: *Execute Decision* performs an `INSERT`, verified directly in SQLite (`tests/test_backend.py`) |
| 3 | Closed-loop evaluation of predicted vs actual cost (`backend/closed_loop.py`) | Decision ROI analytics view |
| 4 | Discrepancies automatically trigger XGBoost re-training (`model_runs` history) | Polished end-to-end workflow: the analyst actively takes part instead of just watching |

## Model performance

Trained on 600 synthetic shipments (25% held out for testing):

| Metric | Value |
|---|---|
| Classifier ROC-AUC | 0.76 |
| Classifier accuracy | 0.77 |
| Regressor MAE (days late) | 1.03 days |

The delays are generated as a noisy random process, so no model can be perfect: an "oracle" that
knows the true delay probabilities used by `ml/data.py` reaches about 0.86 ROC-AUC on the same test
split. The remaining gap of ~0.09 comes mostly from the small training set (450 rows).

Recall at the default 0.5 threshold is low (0.23): few shipments have a true delay probability
above 0.5, so even the oracle only reaches 0.29 recall there. Lowering the threshold to 0.3 raises
the model's recall to about 0.63 at ~0.49 precision; threshold tuning or `scale_pos_weight` are the
natural next steps.

## Configuration

| Variable | Where | Default | Purpose |
|---|---|---|---|
| `SUPPLYPRESCRIPT_CORS_ORIGINS` | backend | `http://localhost:3000,http://127.0.0.1:3000` | comma-separated origins allowed to call the API |
| `NEXT_PUBLIC_API_URL` | `frontend/.env.local` | `http://127.0.0.1:8001` | base URL the dashboard calls |

## Troubleshooting

- **`503 Model not trained yet`** – run `python -m ml.train_model` from the repo root, or press
  *Retrain now* on the Closed Loop tab.
- **Dashboard shows "API offline"** – check the API is on port 8001 and, if the dashboard runs on
  another host/port, add it to `SUPPLYPRESCRIPT_CORS_ORIGINS`.
- **Start from a clean database** – stop the API and delete `data/supplyprescript.db`; it is
  re-created and re-seeded from `data/sample_shipments.csv` on the next start.
- **`409 ... already has an outcome`** – each decision accepts exactly one outcome, so calibration
  and retraining feedback are never counted twice.

## Notes

- The data is fictional and generated by `ml/data.py` with a fixed seed.
- The actual outcomes used by the closed loop are simulated by a deterministic model whose hidden
  "true" costs differ from the estimates (e.g. air freight really costs ~1.2x), so the
  learning behaviour can be demonstrated end to end. Real outcomes can be entered through
  `POST /api/decisions/{id}/outcome`.
