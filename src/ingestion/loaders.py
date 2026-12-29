from __future__ import annotations

from pathlib import Path
from typing import IO

import pandas as pd

from src.config import RAW_DIR
from src.ingestion.generate_raw_sources import generate_all_raw_sources

EXPECTED_FILES = {
    "tenants": "dim_tenants_raw.csv",
    "features": "dim_features_raw.csv",
    "telemetry": "product_telemetry_raw.csv",
    "revenue": "revenue_daily_raw.csv",
    "aws": "aws_cur_raw.csv",
    "gcp": "gcp_billing_raw.csv",
    "azure": "azure_cost_raw.csv",
    "anomalies": "anomaly_ground_truth.csv",
}

FOCUS_UPLOAD_ALIASES = {
    "usage_date": ["usage_date", "date", "ChargePeriodStart", "lineItem/UsageStartDate", "usage_start_time"],
    "provider_name": ["provider_name", "provider", "ProviderName", "cloud"],
    "service_name": ["service_name", "service", "ServiceName", "product/ProductName", "service.description"],
    "service_category": ["service_category", "category", "ServiceCategory", "MeterCategory"],
    "effective_cost_usd": ["effective_cost_usd", "EffectiveCost", "effective_cost", "cost", "BilledCost"],
    "billed_cost_usd": ["billed_cost_usd", "BilledCost", "billed_cost", "UnblendedCost", "cost"],
    "region": ["region", "RegionName", "location", "ResourceLocation"],
}


def ensure_raw_sources(raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    paths = {key: raw_dir / filename for key, filename in EXPECTED_FILES.items()}
    if not all(p.exists() for p in paths.values()):
        return generate_all_raw_sources(output_dir=raw_dir)
    return paths


def load_raw_sources(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    paths = ensure_raw_sources(raw_dir)
    return {name: pd.read_csv(path) for name, path in paths.items()}


def load_uploaded_cloud_csv(file_or_path: Path | str | IO[bytes] | IO[str]) -> pd.DataFrame:
    df = pd.read_csv(file_or_path)
    if df.empty:
        raise ValueError("Uploaded CSV is empty.")

    lower_map = {col.strip().lower(): col for col in df.columns}
    resolved = {}
    for target, candidates in FOCUS_UPLOAD_ALIASES.items():
        for cand in candidates:
            if cand.lower() in lower_map:
                resolved[target] = lower_map[cand.lower()]
                break

    required = ["usage_date", "service_name", "effective_cost_usd"]
    missing = [col for col in required if col not in resolved]
    if missing:
        raise ValueError(f"Uploaded CSV missing required fields: {', '.join(missing)}")

    out = pd.DataFrame()
    out["usage_date"] = pd.to_datetime(df[resolved["usage_date"]], errors="coerce").dt.strftime("%Y-%m-%d")
    out["provider_name"] = (
        df[resolved["provider_name"]].fillna("").astype(str).str.strip().replace({"": "Custom", "nan": "Custom"})
        if "provider_name" in resolved
        else "Custom"
    )
    out["service_name"] = df[resolved["service_name"]].fillna("").astype(str).str.strip()
    out["service_category"] = (
        df[resolved["service_category"]].fillna("").astype(str).str.strip().replace({"": "Other", "nan": "Other"})
        if "service_category" in resolved
        else "Other"
    )
    out["region"] = (
        df[resolved["region"]].fillna("").astype(str).str.strip().replace({"": "global", "nan": "global"})
        if "region" in resolved
        else "global"
    )
    out["effective_cost_usd"] = pd.to_numeric(df[resolved["effective_cost_usd"]], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["billed_cost_usd"] = (
        pd.to_numeric(df[resolved["billed_cost_usd"]], errors="coerce").fillna(out["effective_cost_usd"]).clip(lower=0.0)
        if "billed_cost_usd" in resolved
        else out["effective_cost_usd"]
    )
    out["billed_cost_usd"] = out[["billed_cost_usd", "effective_cost_usd"]].max(axis=1)
    out = out.dropna(subset=["usage_date"]).reset_index(drop=True)
    if out.empty:
        raise ValueError("Uploaded CSV has no valid date rows.")
    return out
