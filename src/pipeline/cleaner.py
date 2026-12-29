from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import FX_RATES_TO_USD

ENV_MAP = {
    "prod": "production",
    "prd": "production",
    "production": "production",
    "staging": "staging",
    "stage": "staging",
    "dev": "development",
    "development": "development",
}

PRICING_MAP = {
    "ondemand": "On-Demand",
    "on-demand": "On-Demand",
    "reserved": "Committed",
    "committed": "Committed",
    "spot": "Spot",
}

SHARED_SERVICES = {"Amazon RDS", "NAT Gateway", "Amazon EKS"}


def _clean_env(series: pd.Series) -> pd.Series:
    cleaned = series.fillna("").astype(str).str.strip().str.lower()
    return cleaned.map(ENV_MAP).fillna("untagged")


def _count_standardized_envs(raw_series: pd.Series, cleaned_series: pd.Series) -> int:
    raw_str = raw_series.fillna("").astype(str).str.strip()
    return int(((raw_str != "") & (cleaned_series != "untagged") & (raw_str != cleaned_series)).sum())


def _clean_tag(series: pd.Series, default: str = "unallocated") -> pd.Series:
    cleaned = series.fillna("").astype(str).str.strip()
    return cleaned.replace({"": default, "nan": default, "None": default})


def _clean_pricing(series: pd.Series) -> pd.Series:
    cleaned = series.fillna("ondemand").astype(str).str.strip().str.lower()
    return cleaned.map(PRICING_MAP).fillna("On-Demand")


def _to_usd(amount: pd.Series, currency: pd.Series) -> pd.Series:
    rates = currency.fillna("USD").astype(str).str.upper().map(FX_RATES_TO_USD).fillna(1.0)
    return (pd.to_numeric(amount, errors="coerce").fillna(0.0) * rates).round(4)


def _clean_aws(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    raw_count = len(df)
    dedup = df.drop_duplicates().copy()
    dups_removed = raw_count - len(dedup)

    env_clean = _clean_env(dedup["resourceTags/user:env"])
    dirty_envs = _count_standardized_envs(dedup["resourceTags/user:env"], env_clean)

    out = pd.DataFrame(
        {
            "usage_date": pd.to_datetime(dedup["lineItem/UsageStartDate"], errors="coerce").dt.strftime("%Y-%m-%d"),
            "provider_name": "AWS",
            "service_category": dedup["product/servicecode"].astype(str).str.strip(),
            "service_name": dedup["product/ProductName"].astype(str).str.strip(),
            "resource_id": dedup["lineItem/ResourceId"].astype(str).str.strip(),
            "region": dedup["product/region"].astype(str).str.strip(),
            "pricing_category": _clean_pricing(dedup["pricing/term"]),
            "charge_type": dedup["lineItem/LineItemType"].astype(str).str.strip(),
            "original_currency": dedup["lineItem/CurrencyCode"].astype(str).str.upper(),
            "consumed_quantity": pd.to_numeric(dedup["lineItem/UsageAmount"], errors="coerce").fillna(0.0).clip(lower=0.0),
            "consumed_unit": dedup["pricing/unit"].astype(str).str.strip(),
            "cpu_util_pct": pd.to_numeric(dedup["metrics/cpu_util_pct"], errors="coerce"),
            "environment_tag": env_clean,
            "team_tag": _clean_tag(dedup["resourceTags/user:team"]),
            "feature_id": _clean_tag(dedup["resourceTags/user:feature"]),
            "tenant_id": _clean_tag(dedup["resourceTags/user:tenant_id"]),
            "billed_cost_usd": _to_usd(dedup["lineItem/UnblendedCost"], dedup["lineItem/CurrencyCode"]),
            "effective_cost_usd": _to_usd(dedup["lineItem/NetUnblendedCost"], dedup["lineItem/CurrencyCode"]),
        }
    )
    stats = {
        "aws_raw_rows": raw_count,
        "aws_duplicates_removed": dups_removed,
        "aws_env_tags_standardized": dirty_envs,
    }
    return out, stats


def _clean_gcp(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    raw_count = len(df)
    dedup = df.drop_duplicates().copy()
    dups_removed = raw_count - len(dedup)

    env_clean = _clean_env(dedup["labels.env"])
    dirty_envs = _count_standardized_envs(dedup["labels.env"], env_clean)
    non_usd = int((dedup["currency"].astype(str).str.upper() != "USD").sum())

    raw_cost = pd.to_numeric(dedup["cost"], errors="coerce").fillna(0.0)
    credits = pd.to_numeric(dedup["credits.amount"], errors="coerce").fillna(0.0)
    net_local = (raw_cost + credits).clip(lower=0.0)

    out = pd.DataFrame(
        {
            "usage_date": pd.to_datetime(dedup["usage_start_time"], errors="coerce").dt.strftime("%Y-%m-%d"),
            "provider_name": "GCP",
            "service_category": dedup["service.category"].astype(str).str.strip(),
            "service_name": dedup["service.description"].astype(str).str.strip(),
            "resource_id": dedup["resource.name"].astype(str).str.strip(),
            "region": dedup["location.region"].astype(str).str.strip(),
            "pricing_category": _clean_pricing(dedup["sku.pricing_tier"]),
            "charge_type": dedup["cost_type"].astype(str).str.strip(),
            "original_currency": dedup["currency"].astype(str).str.upper(),
            "consumed_quantity": pd.to_numeric(dedup["usage.amount"], errors="coerce").fillna(0.0).clip(lower=0.0),
            "consumed_unit": dedup["usage.unit"].astype(str).str.strip(),
            "cpu_util_pct": pd.to_numeric(dedup["metrics.cpu_util_pct"], errors="coerce"),
            "environment_tag": env_clean,
            "team_tag": _clean_tag(dedup["labels.team"]),
            "feature_id": _clean_tag(dedup["labels.feature"]),
            "tenant_id": _clean_tag(dedup["labels.tenant_id"]),
            "billed_cost_usd": _to_usd(raw_cost, dedup["currency"]),
            "effective_cost_usd": _to_usd(net_local, dedup["currency"]),
        }
    )
    stats = {
        "gcp_raw_rows": raw_count,
        "gcp_duplicates_removed": dups_removed,
        "gcp_env_tags_standardized": dirty_envs,
        "gcp_fx_converted_rows": non_usd,
    }
    return out, stats


def _parse_json_tags(series: pd.Series) -> pd.DataFrame:
    parsed = []
    for raw in series.fillna("{}"):
        try:
            obj = json.loads(raw) if isinstance(raw, str) else {}
            if not isinstance(obj, dict):
                obj = {}
        except json.JSONDecodeError:
            obj = {}
        parsed.append(
            {
                "env": obj.get("env", ""),
                "team": obj.get("team", ""),
                "feature": obj.get("feature", ""),
                "tenant_id": obj.get("tenant_id", ""),
            }
        )
    return pd.DataFrame(parsed, index=series.index)


def _clean_azure(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    raw_count = len(df)
    dedup = df.drop_duplicates().copy()
    dups_removed = raw_count - len(dedup)

    tags_df = _parse_json_tags(dedup["Tags"])
    env_clean = _clean_env(tags_df["env"])
    dirty_envs = _count_standardized_envs(tags_df["env"], env_clean)
    non_usd = int((dedup["BillingCurrency"].astype(str).str.upper() != "USD").sum())

    out = pd.DataFrame(
        {
            "usage_date": pd.to_datetime(dedup["Date"], errors="coerce").dt.strftime("%Y-%m-%d"),
            "provider_name": "Azure",
            "service_category": dedup["MeterCategory"].astype(str).str.strip(),
            "service_name": dedup["ServiceName"].astype(str).str.strip(),
            "resource_id": dedup["ResourceId"].astype(str).str.strip(),
            "region": dedup["ResourceLocation"].astype(str).str.strip(),
            "pricing_category": _clean_pricing(dedup["PricingModel"]),
            "charge_type": dedup["ChargeType"].astype(str).str.strip(),
            "original_currency": dedup["BillingCurrency"].astype(str).str.upper(),
            "consumed_quantity": pd.to_numeric(dedup["Quantity"], errors="coerce").fillna(0.0).clip(lower=0.0),
            "consumed_unit": dedup["UnitOfMeasure"].astype(str).str.strip(),
            "cpu_util_pct": pd.to_numeric(dedup["CpuUtilPct"], errors="coerce"),
            "environment_tag": env_clean,
            "team_tag": _clean_tag(tags_df["team"]),
            "feature_id": _clean_tag(tags_df["feature"]),
            "tenant_id": _clean_tag(tags_df["tenant_id"]),
            "billed_cost_usd": _to_usd(dedup["CostInBillingCurrency"], dedup["BillingCurrency"]),
            "effective_cost_usd": _to_usd(dedup["EffectiveCostInBillingCurrency"], dedup["BillingCurrency"]),
        }
    )
    stats = {
        "azure_raw_rows": raw_count,
        "azure_duplicates_removed": dups_removed,
        "azure_env_tags_standardized": dirty_envs,
        "azure_fx_converted_rows": non_usd,
    }
    return out, stats


def clean_all_sources(raw_data: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    aws_clean, aws_stats = _clean_aws(raw_data["aws"])
    gcp_clean, gcp_stats = _clean_gcp(raw_data["gcp"])
    azure_clean, azure_stats = _clean_azure(raw_data["azure"])

    costs = pd.concat([aws_clean, gcp_clean, azure_clean], ignore_index=True)
    costs = costs.dropna(subset=["usage_date"]).reset_index(drop=True)
    costs["billed_cost_usd"] = costs["billed_cost_usd"].clip(lower=0.0)
    costs["effective_cost_usd"] = np.minimum(costs["effective_cost_usd"].clip(lower=0.0), costs["billed_cost_usd"])

    costs["is_tagged_properly"] = (
        (costs["environment_tag"] != "untagged")
        & (costs["team_tag"] != "unallocated")
        & (costs["feature_id"] != "unallocated")
    )

    services = (
        costs[["provider_name", "service_category", "service_name"]]
        .drop_duplicates()
        .sort_values(["provider_name", "service_name"])
        .reset_index(drop=True)
    )
    services["service_id"] = [f"svc_{i + 1:03d}" for i in range(len(services))]
    services["is_shared_platform"] = services["service_name"].isin(SHARED_SERVICES)
    services = services[["service_id", "provider_name", "service_category", "service_name", "is_shared_platform"]]

    costs = costs.merge(
        services[["service_id", "provider_name", "service_category", "service_name"]],
        on=["provider_name", "service_category", "service_name"],
        how="left",
    )
    costs.insert(0, "record_id", [f"rec_{i + 1:06d}" for i in range(len(costs))])

    tenants = raw_data["tenants"].drop_duplicates(subset=["tenant_id"]).copy()
    tenants["contracted_mrr_usd"] = pd.to_numeric(tenants["contracted_mrr_usd"], errors="coerce").fillna(0.0).clip(lower=0.0)

    features = raw_data["features"].drop_duplicates(subset=["feature_id"]).copy()

    telemetry = raw_data["telemetry"].drop_duplicates(subset=["usage_date", "tenant_id", "feature_id"]).copy()
    telemetry["usage_date"] = pd.to_datetime(telemetry["usage_date"]).dt.strftime("%Y-%m-%d")
    for col in ["active_users_dau", "api_requests", "compute_seconds", "storage_gb_day", "ai_tokens_thousands"]:
        telemetry[col] = pd.to_numeric(telemetry[col], errors="coerce").fillna(0).clip(lower=0)

    revenue = raw_data["revenue"].drop_duplicates(subset=["revenue_date", "tenant_id"]).copy()
    revenue["revenue_date"] = pd.to_datetime(revenue["revenue_date"]).dt.strftime("%Y-%m-%d")
    revenue["recognized_revenue_usd"] = pd.to_numeric(revenue["recognized_revenue_usd"], errors="coerce").fillna(0.0).clip(lower=0.0)

    anomalies = raw_data["anomalies"].copy()
    anomalies["usage_date"] = pd.to_datetime(anomalies["usage_date"]).dt.strftime("%Y-%m-%d")

    stats = {
        **aws_stats,
        **gcp_stats,
        **azure_stats,
        "total_raw_billing_rows": aws_stats["aws_raw_rows"] + gcp_stats["gcp_raw_rows"] + azure_stats["azure_raw_rows"],
        "total_clean_billing_rows": len(costs),
        "total_duplicates_removed": (
            aws_stats["aws_duplicates_removed"]
            + gcp_stats["gcp_duplicates_removed"]
            + azure_stats["azure_duplicates_removed"]
        ),
        "total_env_tags_standardized": (
            aws_stats["aws_env_tags_standardized"]
            + gcp_stats["gcp_env_tags_standardized"]
            + azure_stats["azure_env_tags_standardized"]
        ),
        "total_fx_converted_rows": gcp_stats["gcp_fx_converted_rows"] + azure_stats["azure_fx_converted_rows"],
    }

    cleaned = {
        "fact_cloud_costs_focus": costs,
        "dim_services": services,
        "dim_tenants": tenants,
        "dim_features": features,
        "fact_product_telemetry": telemetry,
        "fact_revenue_daily": revenue,
        "anomaly_ground_truth": anomalies,
    }
    return cleaned, stats
