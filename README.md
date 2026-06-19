# Real-Time Fraud Detection with Transaction Sequence Modeling

> Transformer-based sequence classifier that detects "slow-burn" fraud patterns across a customer's transaction history — going beyond single-transaction GBM models.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Portfolio](https://img.shields.io/badge/portfolio-vasumekala--portfolio.netlify.app-orange)](https://vasumekala-portfolio.netlify.app)

## Business Problem

Legacy point-in-time fraud classifiers miss fraud patterns that unfold across a **sequence** of transactions — e.g., a card tester making small test purchases before a large fraudulent one. Banks need models that capture behavioral drift across transaction chains, not just single-transaction features.

## Solution

Build a transformer-based sequence model that takes the **last N transactions per customer** as input and predicts fraud probability for the next transaction. Compare against an XGBoost baseline on flattened features.

## Architecture

```
Transaction History (last 10 txns)
         ↓
  Input Projection Layer
         ↓
  Transformer Encoder (4 heads, 2 layers)
         ↓
  [CLS] Token → MLP → Fraud Probability
         ↓
  PSI-based Drift Monitor → Retraining Trigger
         ↓
  FastAPI Serving Endpoint
```

## Key Components

| Component | Description |
|-----------|-------------|
| `src/models/baseline_xgb.py` | XGBoost baseline with SHAP explainability |
| `src/models/lstm_model.py` | LSTM sequence model |
| `src/models/transformer_model.py` | Transformer encoder sequence model |
| `src/drift_monitor.py` | PSI-based prediction drift monitor |
| `api/main.py` | FastAPI serving endpoint |
| `api/model_card.md` | SR 11-7 aligned model documentation |

## Dataset

**IEEE-CIS Fraud Detection** (Kaggle) — 590K transactions with identity and transaction features, ~3.5% fraud rate.

Download: `kaggle competitions download -c ieee-fraud-detection`

Place raw CSVs in `data/raw/`.

## Quickstart

```bash
pip install -r requirements.txt

# Build sequences and train
python src/train.py --config configs/config.yaml

# Run API
uvicorn api.main:app --reload
```

## Results (TBD)

| Model | ROC-AUC | Avg Precision | FNR |
|-------|---------|--------------|-----|
| XGBoost Baseline | — | — | — |
| LSTM | — | — | — |
| Transformer | — | — | — |

## Expected Impact

> "If deployed, reduces false negative rate on multi-step fraud patterns by X% vs. the GBM baseline, while maintaining false positive rate within Y% — translating to estimated $Z in prevented fraud losses per 100k transactions, based on [assumption]."

## Skills Demonstrated

- Sequence modeling (transformers, LSTM) for tabular time-series
- Imbalanced classification (class weights, threshold tuning)
- SHAP explainability + attention visualization
- Model monitoring (PSI drift detection, retraining triggers)
- Production ML serving (FastAPI + model card documentation)
- SR 11-7 / model governance documentation

---
*Part of Vasu Mekala's Data Science Portfolio — [vasumekala-portfolio.netlify.app](https://vasumekala-portfolio.netlify.app)*
