from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import UNPROFITABLE_COGS_RATIO


def _tenant_daily_dau(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["usage_date", "tenant_id"], as_index=False)["active_users_dau"].max()


def compute_executive_kpis(
    costs: pd.DataFrame,
    allocated_df: pd.DataFrame,
    revenue: pd.DataFrame,
    telemetry: pd.DataFrame,
) -> dict[str, Any]:
    total_billed = float(costs["billed_cost_usd"].sum())
    total_effective = float(costs["effective_cost_usd"].sum())
    esr_pct = ((total_billed - total_effective) / total_billed * 100.0) if total_billed > 0 else 0.0

    committed_spend = float(costs.loc[costs["pricing_category"] == "Committed", "effective_cost_usd"].sum())
    commitment_cov_pct = (committed_spend / total_effective * 100.0) if total_effective > 0 else 0.0

    tagged_spend = float(costs.loc[costs["is_tagged_properly"], "effective_cost_usd"].sum())
    tag_cov_pct = (tagged_spend / total_effective * 100.0) if total_effective > 0 else 0.0

    total_rev = float(revenue["recognized_revenue_usd"].sum())
    total_cogs = float(allocated_df["total_allocated_cogs_usd"].sum())
    gross_margin_usd = total_rev - total_cogs
    gross_margin_pct = (gross_margin_usd / total_rev * 100.0) if total_rev > 0 else 0.0
    cogs_pct_rev = (total_cogs / total_rev * 100.0) if total_rev > 0 else 0.0

    total_requests = float(telemetry["api_requests"].sum())
    total_dau = float(_tenant_daily_dau(telemetry)["active_users_dau"].sum())
    cp1kr = (total_cogs / (total_requests / 1000.0)) if total_requests > 0 else 0.0
    cpdau = (total_cogs / total_dau) if total_dau > 0 else 0.0

    tenant_prof = compute_tenant_profitability(allocated_df, revenue)
    paying = tenant_prof[tenant_prof["plan_tier"] != "Free"]
    margin_negative_count = int((paying["gross_margin_usd"] < 0).sum())
    whale_alert_count = int(paying["is_whale_alert"].sum())

    return {
        "total_billed_usd": round(total_billed, 2),
        "total_effective_usd": round(total_effective, 2),
        "effective_savings_rate_pct": round(esr_pct, 2),
        "commitment_coverage_pct": round(commitment_cov_pct, 2),
        "tag_coverage_pct": round(tag_cov_pct, 2),
        "untagged_spend_usd": round(total_effective - tagged_spend, 2),
        "total_revenue_usd": round(total_rev, 2),
        "total_cloud_cogs_usd": round(total_cogs, 2),
        "cloud_cogs_pct_revenue": round(cogs_pct_rev, 2),
        "cloud_gross_margin_usd": round(gross_margin_usd, 2),
        "cloud_gross_margin_pct": round(gross_margin_pct, 2),
        "cost_per_1k_requests_usd": round(cp1kr, 5),
        "cost_per_dau_usd": round(cpdau, 5),
        "margin_negative_paying_tenants": margin_negative_count,
        "whale_alert_tenants": whale_alert_count,
    }


def compute_tenant_profitability(
    allocated_df: pd.DataFrame,
    revenue: pd.DataFrame,
    tenants: pd.DataFrame | None = None,
) -> pd.DataFrame:
    cogs_by_tenant = allocated_df.groupby(["tenant_id", "plan_tier"], as_index=False).agg(
        direct_cost_usd=("direct_cloud_cost_usd", "sum"),
        shared_cost_usd=("allocated_shared_cost_usd", "sum"),
        total_cogs_usd=("total_allocated_cogs_usd", "sum"),
        api_requests=("api_requests", "sum"),
        ai_tokens_thousands=("ai_tokens_thousands", "sum"),
    )
    dau_by_tenant = _tenant_daily_dau(allocated_df).groupby("tenant_id", as_index=False)["active_users_dau"].sum()
    cogs_by_tenant = cogs_by_tenant.merge(dau_by_tenant, on="tenant_id", how="left")
    cogs_by_tenant["active_users_dau"] = cogs_by_tenant["active_users_dau"].fillna(0)
    rev_by_tenant = revenue.groupby("tenant_id", as_index=False)["recognized_revenue_usd"].sum()
    df = cogs_by_tenant.merge(rev_by_tenant, on="tenant_id", how="left")
    df["recognized_revenue_usd"] = df["recognized_revenue_usd"].fillna(0.0)

    if tenants is not None:
        meta_cols = [c for c in ["tenant_id", "tenant_name", "industry", "region", "contracted_mrr_usd"] if c in tenants.columns]
        df = df.merge(tenants[meta_cols], on="tenant_id", how="left")

    df["gross_margin_usd"] = (df["recognized_revenue_usd"] - df["total_cogs_usd"]).round(2)
    df["cogs_to_revenue_ratio"] = np.where(
        df["recognized_revenue_usd"] > 0,
        df["total_cogs_usd"] / df["recognized_revenue_usd"],
        np.nan,
    )
    df["gross_margin_pct"] = np.where(
        df["recognized_revenue_usd"] > 0,
        (df["gross_margin_usd"] / df["recognized_revenue_usd"]) * 100.0,
        np.nan,
    )
    df["cost_per_1k_requests_usd"] = np.where(
        df["api_requests"] > 0,
        df["total_cogs_usd"] / (df["api_requests"] / 1000.0),
        0.0,
    )
    df["is_margin_negative"] = (df["plan_tier"] != "Free") & (df["gross_margin_usd"] < 0)
    df["is_whale_alert"] = (df["plan_tier"] != "Free") & (
        (df["cogs_to_revenue_ratio"] >= UNPROFITABLE_COGS_RATIO) | (df["gross_margin_usd"] < 0)
    )

    for col in ["direct_cost_usd", "shared_cost_usd", "total_cogs_usd", "recognized_revenue_usd"]:
        df[col] = df[col].round(2)
    return df.sort_values("gross_margin_usd", ascending=True).reset_index(drop=True)


def compute_tier_unit_economics(allocated_df: pd.DataFrame, revenue: pd.DataFrame) -> pd.DataFrame:
    tenant_df = compute_tenant_profitability(allocated_df, revenue)
    tier = tenant_df.groupby("plan_tier", as_index=False).agg(
        tenant_count=("tenant_id", "nunique"),
        recognized_revenue_usd=("recognized_revenue_usd", "sum"),
        total_cogs_usd=("total_cogs_usd", "sum"),
        api_requests=("api_requests", "sum"),
        active_users_dau=("active_users_dau", "sum"),
        whale_alert_count=("is_whale_alert", "sum"),
    )
    tier["gross_margin_usd"] = (tier["recognized_revenue_usd"] - tier["total_cogs_usd"]).round(2)
    tier["gross_margin_pct"] = np.where(
        tier["recognized_revenue_usd"] > 0,
        ((tier["gross_margin_usd"] / tier["recognized_revenue_usd"]) * 100.0).round(2),
        np.nan,
    )
    tier["cost_per_1k_requests_usd"] = np.where(
        tier["api_requests"] > 0,
        np.round(tier["total_cogs_usd"] / (tier["api_requests"] / 1000.0), 5),
        0.0,
    )
    tier["cost_per_dau_usd"] = np.where(
        tier["active_users_dau"] > 0,
        np.round(tier["total_cogs_usd"] / tier["active_users_dau"], 5),
        0.0,
    )

    order = {"Free": 0, "Starter": 1, "Growth": 2, "Enterprise": 3}
    tier["_ord"] = tier["plan_tier"].map(order).fillna(99)
    return tier.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


def compute_feature_unit_economics(allocated_df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    feat = allocated_df.groupby("feature_id", as_index=False).agg(
        direct_cost_usd=("direct_cloud_cost_usd", "sum"),
        shared_cost_usd=("allocated_shared_cost_usd", "sum"),
        total_cogs_usd=("total_allocated_cogs_usd", "sum"),
        api_requests=("api_requests", "sum"),
        active_users_dau=("active_users_dau", "sum"),
        ai_tokens_thousands=("ai_tokens_thousands", "sum"),
    )
    feat = feat.merge(features, on="feature_id", how="left")
    feat["cost_per_1k_requests_usd"] = np.where(
        feat["api_requests"] > 0,
        np.round(feat["total_cogs_usd"] / (feat["api_requests"] / 1000.0), 5),
        0.0,
    )
    feat["cost_per_dau_usd"] = np.where(
        feat["active_users_dau"] > 0,
        np.round(feat["total_cogs_usd"] / feat["active_users_dau"], 5),
        0.0,
    )
    for col in ["direct_cost_usd", "shared_cost_usd", "total_cogs_usd"]:
        feat[col] = feat[col].round(2)
    return feat.sort_values("total_cogs_usd", ascending=False).reset_index(drop=True)


def compute_wow_service_variance(costs: pd.DataFrame) -> pd.DataFrame:
    df = costs.copy()
    df["usage_dt"] = pd.to_datetime(df["usage_date"])
    max_dt = df["usage_dt"].max()
    curr_start = max_dt - pd.Timedelta(days=6)
    prev_start = max_dt - pd.Timedelta(days=13)

    curr = (
        df[df["usage_dt"] >= curr_start]
        .groupby("service_name", as_index=False)["effective_cost_usd"]
        .sum()
        .rename(columns={"effective_cost_usd": "current_week_usd"})
    )
    prev = (
        df[(df["usage_dt"] >= prev_start) & (df["usage_dt"] < curr_start)]
        .groupby("service_name", as_index=False)["effective_cost_usd"]
        .sum()
        .rename(columns={"effective_cost_usd": "previous_week_usd"})
    )
    merged = prev.merge(curr, on="service_name", how="outer").fillna(0.0)
    merged["delta_usd"] = (merged["current_week_usd"] - merged["previous_week_usd"]).round(2)
    merged["delta_pct"] = np.where(
        merged["previous_week_usd"] > 0,
        ((merged["delta_usd"] / merged["previous_week_usd"]) * 100.0).round(2),
        0.0,
    )
    return merged.sort_values("delta_usd", ascending=False).reset_index(drop=True)
