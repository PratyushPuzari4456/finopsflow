# FinOpsFlow: Cloud Cost Intelligence & Unit Economics Engine

**FinOpsFlow** is a multi-cloud Data Analytics & SaaS Unit Economics platform built during the **Infotact Solutions Data Analytics Internship**.

## Project Overview
- **Project Title:** "FinOpsFlow": Cloud Cost Intelligence & Unit Economics Engine
- **Domain:** Data Analytics
- **Core Capabilities (Planned):**
  1. Multi-cloud billing normalization (AWS CUR, GCP Billing, Azure Cost) aligned with the FinOps FOCUS schema.
  2. Data cleaning, FX normalization, deduplication, and tag hygiene validation.
  3. Telemetry-driven shared cost allocation & SaaS unit economics (Cost per 1,000 API Requests, Cost per DAU, Tenant Cloud Gross Margin %).
  4. Cloud spend anomaly detection & 30-day budget forecasting with model evaluation benchmarks.
  5. Interactive executive dashboard & automated analytical reporting.

## Repository Structure
- `src/` — Data ingestion, cleaning, validation, DuckDB warehouse, unit economics KPIs, and ML models
- `sql/` — Silver & Gold analytical SQL definitions
- `app/` — Interactive Streamlit + Plotly FinOps dashboard
- `deliverables/` — Project report, data dictionary, model evaluation results, and presentation deck
- `tests/` — Automated pipeline & analytics unit tests
