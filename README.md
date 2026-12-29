# Fraud Detection Platform

Real-time fraud scoring for Indonesian e-wallet transactions: leakage-safe
behavioral features, cost-based decision thresholds, SHAP explanations, and a
FastAPI scoring service — built end to end on a reproducible synthetic
transaction stream (no external dataset required).

## Results (time-based validation, 134,689 test transactions, 590 fraud)

| Model | PR-AUC | ROC-AUC | P@500 | Recall @ cost-optimal | Operational cost |
|---|---|---|---|---|---|
| Isolation Forest (unsupervised) | 0.407 | 0.900 | 0.468 | 47.3% | 13,502 |
| HistGradientBoosting (supervised) | **0.905** | **0.968** | **0.950** | **93.9%** | **1,691** |

Cost model: a missed fraud costs 40× a false alarm. The supervised model is
8× cheaper to operate than the unsupervised cold-start baseline. Top SHAP
drivers: transactions in the last hour, minutes since previous transaction,
and amount vs the user's own median.

## Design decisions

- **Leakage-safe features.** Every rolling/expanding feature is shifted by
  one transaction, so scoring only ever sees the past — the same constraint a
  production risk service faces.
- **PR-AUC over accuracy.** At a 0.23% fraud rate, accuracy is meaningless;
  precision-recall and precision@k reflect the analyst-review reality.
- **Cost-based threshold.** The operating point minimizes
  `FP × 1 + FN × 40`, not F1 — thresholds are business decisions.
- **Four labeled fraud patterns** in the generator: account takeover bursts,
  velocity attacks, mule fan-out, and amount anomalies.

## Streaming & monitoring (Milestone 3)

Transactions are scored one by one with incremental per-user state
(sorted amount history for expanding median/p95, a 24h deque for
velocity windows) instead of batch recomputation. Streaming features
are **exactly equivalent** to the batch pipeline — max absolute
difference 1.8e-15 across all 17 features on the 134,689-transaction
test period, enforced by a unit test — so streaming PR-AUC equals
batch PR-AUC (**0.905**). Measured per-transaction latency (feature
computation + inference, single thread): **p50 0.89 ms, p95 4.7 ms**,
mean throughput 292 tx/s on shared CPU (p99 tail reflects CPU
contention, not the algorithm).

**Drift monitoring (PSI).** Per-feature Population Stability Index
between the train (reference) and test (current) periods: only
`new_beneficiary` shifted moderately (PSI 0.149 — beneficiary novelty
decays as users accumulate history); the other 16 features stayed
stable (< 0.05). A weekly PSI series against the first week shows the
expected warm-up drift in velocity features (`tx_count_24h` PSI up to
0.78) as per-user history fills in — exactly the false-alarm pattern a
monitoring baseline must account for. The Streamlit dashboard
(`src/dashboard.py`) shows daily rolling PR-AUC, alert volume (805
alerts over the 15-day test period at the cost-optimal threshold),
weekly PSI, and the per-feature table.

**Delayed-label feedback loop.** Fraud labels mature 3–7 days after
the transaction. Retraining at the test boundary, naive retraining on
fresh data (unmatured fraud still labeled legitimate) degrades PR-AUC
from 0.905 to **0.848 at 3-day delay and 0.803 at 7-day delay**.
Training only on matured labels recovers most of the loss (**0.878 /
0.859**) at the cost of a staler training set; at 5-day delay the two
strategies are within noise (0.882 naive vs 0.873 matured-only).
Policy: retrain on matured labels only.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install pandas numpy scikit-learn shap fastapi uvicorn pyarrow pytest
PYTHONPATH=. .venv/bin/python src/generate_data.py   # 538,757 transactions
PYTHONPATH=src .venv/bin/python src/train.py          # models + metrics
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q     # leakage + label tests
PYTHONPATH=src .venv/bin/python src/run_m3.py          # streaming + drift + delayed labels
PYTHONPATH=src .venv/bin/streamlit run src/dashboard.py  # monitoring dashboard
PYTHONPATH=src .venv/bin/uvicorn serve:app --port 8791
curl -X POST localhost:8791/score -H 'Content-Type: application/json' -d '{...}'
```

## Roadmap

- [x] Synthetic data generator with labeled fraud patterns
- [x] Leakage-safe behavioral features
- [x] Unsupervised vs supervised models, cost-based threshold, SHAP
- [x] FastAPI scoring service
- [x] Streaming scoring with incremental features + latency budget
- [x] Drift monitoring (PSI) and delayed-label retraining
- [x] Docker + CI (GitHub Actions: ruff + pytest) + Render blueprint (`render.yaml`)

## Architecture & deployment (Milestone 4)

```mermaid
flowchart LR
  A[Synthetic e-wallet stream] --> B[Leakage-safe features]
  B --> C[HistGradientBoosting PR-AUC 0.905]
  C --> D[FastAPI /score threshold 0.1519]
  D --> E{block / allow}
  B --> F[Streaming store p50 0.89 ms]
  F --> G[PSI drift + delayed-label policy]
```

| Milestone | Verified result |
|---|---|
| M1–M2 | 538,757 tx, PR-AUC 0.905, ROC-AUC 0.968, P@500 0.950, recall 93.9% |
| M3 | Streaming = batch PR-AUC 0.905, max feature diff 1.8e-15, p50 0.89 ms |
| M4 | Dockerfile + Render blueprint, GitHub Actions CI (ruff + pytest), API tests: takeover pattern proba 0.9864 -> block, normal 0.0136 -> allow |

Run with Docker:

```bash
docker build -t fraud-detection-platform .
docker run -p 8000:8000 fraud-detection-platform
curl localhost:8000/health
```

Public demo: `render.yaml` is a free-tier Render blueprint (Docker runtime,
health check `/health`). Deploying it needs the repo owner's Render account
connection — no demo URL is claimed until that deploy is verified live.
