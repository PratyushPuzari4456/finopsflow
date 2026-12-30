from __future__ import annotations

import numpy as np
import pandas as pd

DRIVER_WEIGHTS = {
    "feat_core_api": "api_requests",
    "feat_analytics": "compute_seconds",
    "feat_ai_copilot": "ai_tokens_thousands",
    "feat_ingest": "storage_gb_day",
}


def _compute_driver_value(telemetry: pd.DataFrame) -> pd.Series:
    vals = np.zeros(len(telemetry), dtype=float)
    for feat_id, col in DRIVER_WEIGHTS.items():
        mask = telemetry["feature_id"] == feat_id
        vals[mask] = telemetry.loc[mask, col].to_numpy(dtype=float)
    fallback_mask = vals <= 0
    vals[fallback_mask] = telemetry.loc[fallback_mask, "api_requests"].to_numpy(dtype=float)
    return pd.Series(vals, index=telemetry.index)


def allocate_cloud_costs(
    costs: pd.DataFrame,
    telemetry: pd.DataFrame,
    revenue: pd.DataFrame,
    mode: str = "telemetry",
) -> pd.DataFrame:
    if mode not in {"telemetry", "even", "revenue"}:
        raise ValueError(f"Unsupported allocation mode: {mode}")

    base = telemetry[
        [
            "usage_date",
            "tenant_id",
            "feature_id",
            "active_users_dau",
            "api_requests",
            "compute_seconds",
            "storage_gb_day",
            "ai_tokens_thousands",
        ]
    ].copy()
    rev_lookup = revenue[["revenue_date", "tenant_id", "plan_tier", "recognized_revenue_usd"]].rename(
        columns={"revenue_date": "usage_date"}
    )
    tier_map = revenue.drop_duplicates(subset=["tenant_id"]).set_index("tenant_id")["plan_tier"].to_dict()

    base = base.merge(rev_lookup, on=["usage_date", "tenant_id"], how="left")
    base["recognized_revenue_usd"] = base["recognized_revenue_usd"].fillna(0.0)
    base["driver_val"] = _compute_driver_value(base)

    tenant_day_api = base.groupby(["usage_date", "tenant_id"])["api_requests"].transform("sum").replace(0, 1)
    base["allocated_revenue_usd"] = (base["recognized_revenue_usd"] * (base["api_requests"] / tenant_day_api)).round(6)

    direct_mask = (costs["tenant_id"] != "unallocated") & (costs["feature_id"] != "unallocated")
    direct = (
        costs.loc[direct_mask]
        .groupby(["usage_date", "tenant_id", "feature_id"], as_index=False)["effective_cost_usd"]
        .sum()
        .rename(columns={"effective_cost_usd": "direct_cloud_cost_usd"})
    )

    feat_shared_mask = (costs["tenant_id"] == "unallocated") & (costs["feature_id"] != "unallocated")
    feat_shared = (
        costs.loc[feat_shared_mask]
        .groupby(["usage_date", "feature_id"], as_index=False)["effective_cost_usd"]
        .sum()
        .rename(columns={"effective_cost_usd": "feat_shared_pool_usd"})
    )

    unalloc_mask = costs["feature_id"] == "unallocated"
    global_shared = (
        costs.loc[unalloc_mask]
        .groupby(["usage_date"], as_index=False)["effective_cost_usd"]
        .sum()
        .rename(columns={"effective_cost_usd": "global_shared_pool_usd"})
    )

    if mode == "telemetry":
        base["feat_weight_raw"] = base["driver_val"].clip(lower=1e-6)
        base["global_weight_raw"] = base["api_requests"].astype(float).clip(lower=1e-6)
    elif mode == "revenue":
        base["feat_weight_raw"] = base["allocated_revenue_usd"].clip(lower=0.01)
        base["global_weight_raw"] = base["allocated_revenue_usd"].clip(lower=0.01)
    else:
        base["feat_weight_raw"] = 1.0
        base["global_weight_raw"] = 1.0

    feat_sum = base.groupby(["usage_date", "feature_id"])["feat_weight_raw"].transform("sum").replace(0, 1.0)
    global_sum = base.groupby(["usage_date"])["global_weight_raw"].transform("sum").replace(0, 1.0)
    base["feat_weight"] = base["feat_weight_raw"] / feat_sum
    base["global_weight"] = base["global_weight_raw"] / global_sum

    base = base.merge(feat_shared, on=["usage_date", "feature_id"], how="left")
    base = base.merge(global_shared, on=["usage_date"], how="left")
    base["allocated_shared_cost_usd"] = (
        base["feat_shared_pool_usd"].fillna(0.0) * base["feat_weight"]
        + base["global_shared_pool_usd"].fillna(0.0) * base["global_weight"]
    )

    out = base.merge(direct, on=["usage_date", "tenant_id", "feature_id"], how="outer")
    for col in ["active_users_dau", "api_requests", "compute_seconds", "storage_gb_day", "ai_tokens_thousands"]:
        out[col] = out[col].fillna(0)
    out["plan_tier"] = out["plan_tier"].fillna(out["tenant_id"].map(tier_map)).fillna("Unknown")
    out["direct_cloud_cost_usd"] = out["direct_cloud_cost_usd"].fillna(0.0)
    out["allocated_shared_cost_usd"] = out["allocated_shared_cost_usd"].fillna(0.0)
    out["allocated_revenue_usd"] = out["allocated_revenue_usd"].fillna(0.0)
    out["total_allocated_cogs_usd"] = out["direct_cloud_cost_usd"] + out["allocated_shared_cost_usd"]

    out["gross_margin_usd"] = out["allocated_revenue_usd"] - out["total_allocated_cogs_usd"]
    out["gross_margin_pct"] = np.where(
        out["allocated_revenue_usd"] > 0,
        (out["gross_margin_usd"] / out["allocated_revenue_usd"]) * 100.0,
        np.nan,
    )
    out["cost_per_1k_requests_usd"] = np.where(
        out["api_requests"] > 0,
        out["total_allocated_cogs_usd"] / (out["api_requests"] / 1000.0),
        0.0,
    )
    out["cost_per_dau_usd"] = np.where(
        out["active_users_dau"] > 0,
        out["total_allocated_cogs_usd"] / out["active_users_dau"],
        0.0,
    )

    cols = [
        "usage_date",
        "tenant_id",
        "plan_tier",
        "feature_id",
        "active_users_dau",
        "api_requests",
        "compute_seconds",
        "storage_gb_day",
        "ai_tokens_thousands",
        "direct_cloud_cost_usd",
        "allocated_shared_cost_usd",
        "total_allocated_cogs_usd",
        "allocated_revenue_usd",
        "gross_margin_usd",
        "gross_margin_pct",
        "cost_per_1k_requests_usd",
        "cost_per_dau_usd",
    ]
    return out[cols].reset_index(drop=True)
