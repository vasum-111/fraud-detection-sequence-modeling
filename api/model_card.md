# Model Card — Fraud Detection Sequence Model

## Model Summary
Transformer-based sequence classifier predicting fraud probability for the next transaction
given the last N transactions in a customer's history.

## Intended Use
- **Primary use**: Real-time fraud scoring at transaction authorization
- **Out-of-scope**: Batch retrospective fraud investigation

## Training Data
- Dataset: IEEE-CIS Fraud Detection (Kaggle)
- Period: [fill in]
- Class balance: ~3.5% positive (fraud)

## Performance
| Metric | XGB Baseline | LSTM | Transformer |
|--------|-------------|------|-------------|
| ROC-AUC | TBD | TBD | TBD |
| Avg Precision | TBD | TBD | TBD |
| FNR (fraud missed) | TBD | TBD | TBD |

## Limitations
- Sequence model requires at least N prior transactions per customer
- New customers (cold-start) fall back to XGB baseline
- Performance not validated on non-US card networks

## Fairness Considerations
- Segment performance by merchant category, card type, and geography to be documented

## SR 11-7 Alignment
- Model documentation, validation, and ongoing monitoring procedures are in place
- Retraining triggered when PSI > 0.2 on prediction score distribution
