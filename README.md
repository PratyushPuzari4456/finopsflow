# FinOpsFlow

Cloud cost intelligence and SaaS unit economics project built for the Infotact Solutions Data Analytics internship.

## What It Does
- **Data pipeline (Stage 1):** Normalizes AWS CUR, GCP Billing, and Azure Cost exports into a common FinOps FOCUS schema, removes duplicates, converts EUR/INR to USD, nets GCP credits, standardizes tags, and runs 9 data quality checks.
- **Warehouse & unit economics (Stage 2):** Loads cleaned data into DuckDB with Silver/Gold SQL views, allocates shared and untagged platform spend across tenants and features (`telemetry`, `even`, or `revenue` mode), computes SaaS unit economics (`Gross Margin %`, `CP1KR`, `CPDAU`, whale tenant flags), and estimates monthly savings from right-sizing, orphaned storage, commitment gaps, and pricing alignment.
- **ML models & evaluation (Stage 3):** Benchmarks 3 anomaly detectors (Modified Z-Score, STL residual, Isolation Forest) with root-cause attribution and 3 spend forecasters (Seasonal Naive, Holt-Winters, HistGradientBoosting) on a 30-day out-of-time holdout split.

## Project Layout
- `src/config.py` — paths, FX rates, budget, and FinOps thresholds
- `src/ingestion/` — multi-cloud and SaaS dataset generator plus CSV upload loader
- `src/pipeline/` — FOCUS cleaner, quality validator, DuckDB warehouse loader, and cost allocator
- `src/analytics/` — unit economics KPI engine and waste/savings optimizer
- `src/models/` — anomaly detection, 30-day forecasting, and model evaluation suite
- `sql/` — DuckDB Silver and Gold analytical SQL views
- `deliverables/` — generated evaluation report and metrics outputs
- `tests/` — pytest suite covering ingestion, cleaning, warehouse, KPIs, optimizer, and ML models

## Setup and Run
```bash
pip install -r requirements.txt
python -m src.pipeline.validator
python -m src.models.evaluator
pytest -v
```
