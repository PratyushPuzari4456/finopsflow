# Model Evaluation Results

Benchmarks produced from the cleaned 180-day multi-cloud dataset (`AWS`, `GCP`, `Azure`).

## 1. Anomaly Detection Benchmark
Evaluated at `(usage_date, provider_name, service_name)` granularity against 8 labeled cost spike events. All rolling baseline features are shifted by one day (`shift(1)`) so anomalies do not inflate their own baselines.

| Model | Precision | Recall | F1 | ROC-AUC | TP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| modified_zscore | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8 | 0 | 0 |
| stl_residual | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8 | 0 | 0 |
| isolation_forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8 | 0 | 0 |

- **Selected model:** `modified_zscore` (highest F1, tie-broken by ROC-AUC).
- **Root-cause alerts generated:** 8 service-day incidents mapped to top resource, feature, and tenant.

## 2. 30-Day Spend Forecasting Benchmark
Time-ordered split: first 150 days for training, final 30 days as an out-of-time holdout test set.

| Model | MAPE | RMSE (USD) | MAE (USD) | R2 |
| :--- | :---: | :---: | :---: | :---: |
| holt_winters | 2.56% | $78.21 | $33.22 | 0.7952 |
| hist_gbr | 2.59% | $74.68 | $32.43 | 0.8133 |
| seasonal_naive | 2.76% | $68.09 | $33.77 | 0.8448 |

- **Selected model:** `holt_winters` (lowest MAPE, tie-broken by RMSE).

## 3. Next 30-Day Budget Projection (holt_winters)
- Projected 30-day spend: **$34,148.56**
- Monthly budget: **$35,000.00**
- Variance to budget: **$-851.44**
- Budget breach probability: **4.8%**
