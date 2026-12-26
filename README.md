# FinOpsFlow

Cloud cost intelligence and SaaS unit economics project built for the Infotact Solutions Data Analytics internship.

## What It Does
- Normalizes multi-cloud billing exports (AWS CUR, GCP Billing, Azure Cost) into a common FinOps FOCUS schema.
- Cleans raw billing issues: duplicate rows, mixed currencies (USD, EUR, INR), inconsistent tags, and credit adjustments.
- Validates data quality and tracks tag coverage before downstream SQL analytics, unit economics, anomaly detection, and forecasting.

## Project Layout
- `src/config.py` — paths, FX rates, and FinOps thresholds
- `src/ingestion/` — multi-cloud and SaaS dataset generator plus CSV upload loaders
- `src/pipeline/` — FOCUS normalization, cleaning, and data quality audit checks
- `tests/` — unit tests for each stage

## Setup and Run
```bash
pip install -r requirements.txt
python -m src.pipeline.validator
pytest -v
```
