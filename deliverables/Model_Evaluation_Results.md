# Model Evaluation Results

Benchmarks produced from the cleaned 180-day multi-cloud dataset (`AWS`, `GCP`, `Azure`).

## 1. Anomaly Detection Benchmark
Evaluated at `(usage_date, provider_name, service_name)` granularity against 8 labeled cost spike events. All rolling baseline features are shifted by one day (`shift(1)`) so anomalies do not inflate their own baselines.

| Model | Precision | Recall | F1 | ROC-AUC | TP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| stl_residual | 0.5833 | 0.8750 | 0.7000 | 0.9978 | 7 | 5 | 1 |
| modified_zscore | 0.7143 | 0.6250 | 0.6667 | 0.9493 | 5 | 2 | 3 |
| isolation_forest | 0.4667 | 0.8750 | 0.6087 | 0.9906 | 7 | 8 | 1 |

- **Selected model:** `stl_residual` (highest F1, tie-broken by ROC-AUC).
- **Root-cause alerts generated:** 12 service-day incidents mapped to top resource, feature, and tenant.

## 2. 30-Day Spend Forecasting Benchmark
Time-ordered split: first 150 days for training, final 30 days as an out-of-time holdout test set.

| Model | MAPE | RMSE (USD) | MAE (USD) | R2 |
| :--- | :---: | :---: | :---: | :---: |
| holt_winters | 2.96% | $45.62 | $33.44 | 0.9120 |
| hist_gbr | 3.70% | $54.69 | $40.16 | 0.8736 |
| seasonal_naive | 5.87% | $77.05 | $64.53 | 0.7491 |

- **Selected model:** `holt_winters` (lowest MAPE, tie-broken by RMSE).

## 3. Next 30-Day Budget Projection (holt_winters)
- Projected 30-day spend: **$34,183.95**
- Monthly budget: **$52,000.00**
- Variance to budget: **$-17,816.05**
- Budget breach probability: **0.0%**
