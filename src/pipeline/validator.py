from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import AUDIT_PATH, RAW_DIR
from src.ingestion.loaders import load_raw_sources
from src.pipeline.cleaner import clean_all_sources

REQUIRED_COST_COLS = [
    "record_id",
    "usage_date",
    "provider_name",
    "service_id",
    "service_category",
    "service_name",
    "resource_id",
    "region",
    "pricing_category",
    "environment_tag",
    "team_tag",
    "feature_id",
    "tenant_id",
    "is_tagged_properly",
    "billed_cost_usd",
    "effective_cost_usd",
]


def validate_cleaned_data(
    cleaned: dict[str, pd.DataFrame],
    cleaning_stats: dict[str, Any],
    audit_path: Path | None = AUDIT_PATH,
) -> dict[str, Any]:
    costs = cleaned["fact_cloud_costs_focus"]
    tenants = cleaned["dim_tenants"]
    features = cleaned["dim_features"]
    telemetry = cleaned["fact_product_telemetry"]
    revenue = cleaned["fact_revenue_daily"]

    valid_tenant_ids = set(tenants["tenant_id"])
    valid_feature_ids = set(features["feature_id"])

    tagged_tenants = set(costs.loc[costs["tenant_id"] != "unallocated", "tenant_id"])
    tagged_features = set(costs.loc[costs["feature_id"] != "unallocated", "feature_id"])

    checks = {
        "schema_columns_present": all(col in costs.columns for col in REQUIRED_COST_COLS),
        "no_null_critical_fields": int(
            costs[["record_id", "usage_date", "provider_name", "service_name", "effective_cost_usd"]].isna().sum().sum()
        ) == 0,
        "no_duplicate_record_ids": bool(costs["record_id"].is_unique),
        "non_negative_costs": bool((costs["effective_cost_usd"] >= 0).all() and (costs["billed_cost_usd"] >= 0).all()),
        "effective_le_billed": bool((costs["effective_cost_usd"] <= costs["billed_cost_usd"] + 1e-6).all()),
        "valid_environment_values": set(costs["environment_tag"]).issubset({"production", "staging", "development", "untagged"}),
        "tenant_referential_integrity": tagged_tenants.issubset(valid_tenant_ids)
        and set(telemetry["tenant_id"]).issubset(valid_tenant_ids)
        and set(revenue["tenant_id"]).issubset(valid_tenant_ids),
        "feature_referential_integrity": tagged_features.issubset(valid_feature_ids)
        and set(telemetry["feature_id"]).issubset(valid_feature_ids),
        "aligned_date_coverage": (
            costs["usage_date"].nunique() == telemetry["usage_date"].nunique() == revenue["revenue_date"].nunique()
        ),
    }

    total_spend = float(costs["effective_cost_usd"].sum())
    tagged_spend = float(costs.loc[costs["is_tagged_properly"], "effective_cost_usd"].sum())

    audit = {
        "all_checks_passed": all(checks.values()),
        "checks": checks,
        "cleaning_summary": cleaning_stats,
        "quality_metrics": {
            "days_covered": int(costs["usage_date"].nunique()),
            "providers": sorted(costs["provider_name"].unique().tolist()),
            "total_billed_cost_usd": round(float(costs["billed_cost_usd"].sum()), 2),
            "total_effective_cost_usd": round(total_spend, 2),
            "tag_coverage_by_rows_pct": round(float(costs["is_tagged_properly"].mean() * 100), 2),
            "tag_coverage_by_spend_pct": round((tagged_spend / total_spend * 100) if total_spend > 0 else 0.0, 2),
            "untagged_spend_usd": round(total_spend - tagged_spend, 2),
            "tenant_count": int(len(tenants)),
            "telemetry_rows": int(len(telemetry)),
            "revenue_rows": int(len(revenue)),
        },
    }

    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return audit


def run_stage1_pipeline(raw_dir: Path = RAW_DIR, audit_path: Path = AUDIT_PATH) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    raw = load_raw_sources(raw_dir)
    cleaned, stats = clean_all_sources(raw)
    audit = validate_cleaned_data(cleaned, stats, audit_path=audit_path)
    return cleaned, audit


if __name__ == "__main__":
    _, report = run_stage1_pipeline()
    print(json.dumps(report, indent=2))
