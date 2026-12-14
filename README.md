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

## Run it

```bash
python -m venv .venv && .venv/bin/pip install pandas numpy scikit-learn shap fastapi uvicorn pyarrow pytest
PYTHONPATH=. .venv/bin/python src/generate_data.py   # 538,757 transactions
PYTHONPATH=src .venv/bin/python src/train.py          # models + metrics
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q     # leakage + label tests
PYTHONPATH=src .venv/bin/uvicorn serve:app --port 8791
curl -X POST localhost:8791/score -H 'Content-Type: application/json' -d '{...}'
```

## Roadmap

- [x] Synthetic data generator with labeled fraud patterns
- [x] Leakage-safe behavioral features
- [x] Unsupervised vs supervised models, cost-based threshold, SHAP
- [x] FastAPI scoring service
- [ ] Streaming scoring with incremental features + latency budget
- [ ] Drift monitoring (PSI) and delayed-label retraining
- [ ] Docker + CI + public deployment
