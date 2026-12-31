from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.analytics.kpi_engine import compute_tenant_profitability
from src.config import (
    COMMITMENT_SAVINGS_FACTOR,
    IDLE_CPU_THRESHOLD_PCT,
    RIGHTSIZE_SAVINGS_FACTOR,
)


def _priority_label(monthly_savings: float) -> str:
    if monthly_savings >= 1000.0:
        return "High"
    if monthly_savings >= 300.0:
        return "Medium"
    return "Low"


def generate_optimization_recommendations(
    costs: pd.DataFrame,
    allocated_df: pd.DataFrame,
    revenue: pd.DataFrame,
    tenants: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    days_observed = max(int(costs["usage_date"].nunique()), 1)
    months_observed = days_observed / 30.0
    rows: list[dict[str, Any]] = []

    # 1. Right-sizing underutilized On-Demand compute instances
    rightsized_resource_ids: set[str] = set()
    compute_od = costs[
        (costs["service_category"] == "Compute")
        & (costs["pricing_category"] == "On-Demand")
        & (costs["cpu_util_pct"].notna())
    ]
    if not compute_od.empty:
        res_stats = compute_od.groupby(["provider_name", "service_name", "resource_id"], as_index=False).agg(
            avg_cpu=("cpu_util_pct", "mean"),
            total_spend=("effective_cost_usd", "sum"),
        )
        idle_res = res_stats[res_stats["avg_cpu"] < IDLE_CPU_THRESHOLD_PCT]
        rightsized_resource_ids = set(idle_res["resource_id"].astype(str))
        for r in idle_res.itertuples(index=False):
            monthly_cost = float(r.total_spend) / months_observed
            savings = monthly_cost * RIGHTSIZE_SAVINGS_FACTOR
            rows.append(
                {
                    "category": "Right-Sizing",
                    "savings_type": "Cloud Cost Reduction",
                    "provider_name": r.provider_name,
                    "target_entity": r.resource_id,
                    "current_monthly_cost_usd": round(monthly_cost, 2),
                    "estimated_monthly_savings_usd": round(savings, 2),
                    "priority": _priority_label(savings),
                    "action_summary": (
                        f"Downsize {r.service_name} instance ({r.avg_cpu:.1f}% avg CPU) by one tier."
                    ),
                }
            )

    # 2. Orphaned or idle storage volumes
    storage = costs[costs["service_category"] == "Storage"].copy()
    if not storage.empty:
        orphan_mask = (
            (storage["cpu_util_pct"].fillna(-1) == 0.0)
            | storage["resource_id"].str.contains("orphan", case=False, na=False)
        )
        orphans = storage[orphan_mask]
        if not orphans.empty:
            orphan_stats = orphans.groupby(["provider_name", "service_name", "resource_id"], as_index=False).agg(
                total_spend=("effective_cost_usd", "sum")
            )
            for r in orphan_stats.itertuples(index=False):
                monthly_cost = float(r.total_spend) / months_observed
                rows.append(
                    {
                        "category": "Orphaned Storage",
                        "savings_type": "Cloud Cost Reduction",
                        "provider_name": r.provider_name,
                        "target_entity": r.resource_id,
                        "current_monthly_cost_usd": round(monthly_cost, 2),
                        "estimated_monthly_savings_usd": round(monthly_cost, 2),
                        "priority": _priority_label(monthly_cost),
                        "action_summary": f"Snapshot and delete unattached {r.service_name} volume.",
                    }
                )

    # 3. Commitment coverage gap based on post-rightsizing P15 daily On-Demand compute baseline
    od_compute = costs[
        (costs["service_category"] == "Compute") & (costs["pricing_category"] == "On-Demand")
    ].copy()
    if not od_compute.empty:
        if rightsized_resource_ids:
            rs_mask = od_compute["resource_id"].astype(str).isin(rightsized_resource_ids)
            od_compute.loc[rs_mask, "effective_cost_usd"] *= 1.0 - RIGHTSIZE_SAVINGS_FACTOR

        daily_od = od_compute.groupby(["provider_name", "usage_date"], as_index=False)["effective_cost_usd"].sum()
        for provider, grp in daily_od.groupby("provider_name"):
            p15_daily = float(np.percentile(grp["effective_cost_usd"], 15))
            if p15_daily <= 0:
                continue
            baseline_monthly = p15_daily * 30.0
            savings = baseline_monthly * COMMITMENT_SAVINGS_FACTOR
            rows.append(
                {
                    "category": "Commitment Coverage",
                    "savings_type": "Cloud Cost Reduction",
                    "provider_name": str(provider),
                    "target_entity": f"{provider} On-Demand Compute Baseline",
                    "current_monthly_cost_usd": round(baseline_monthly, 2),
                    "estimated_monthly_savings_usd": round(savings, 2),
                    "priority": _priority_label(savings),
                    "action_summary": (
                        f"Cover post-rightsizing P15 baseline (${p15_daily:.0f}/day) with Reserved/Savings Plans."
                    ),
                }
            )

    # 4. Unprofitable / high-COGS paying tenant pricing alerts
    tenant_prof = compute_tenant_profitability(allocated_df, revenue, tenants=tenants)
    alerts = tenant_prof[tenant_prof["is_whale_alert"]]
    for r in alerts.itertuples(index=False):
        monthly_cogs = float(r.total_cogs_usd) / months_observed
        monthly_rev = float(r.recognized_revenue_usd) / months_observed
        recovery = max(0.0, monthly_cogs - 0.50 * monthly_rev)
        if recovery <= 0:
            continue
        rows.append(
            {
                "category": "Pricing Alignment",
                "savings_type": "Margin Recovery",
                "provider_name": "Multi-Cloud",
                "target_entity": str(r.tenant_id),
                "current_monthly_cost_usd": round(monthly_cogs, 2),
                "estimated_monthly_savings_usd": round(recovery, 2),
                "priority": _priority_label(recovery),
                "action_summary": (
                    f"{r.plan_tier} tenant COGS is {r.cogs_to_revenue_ratio * 100:.0f}% of revenue; "
                    "review usage quota or move to Enterprise tier."
                ),
            }
        )

    columns = [
        "category",
        "savings_type",
        "provider_name",
        "target_entity",
        "current_monthly_cost_usd",
        "estimated_monthly_savings_usd",
        "priority",
        "action_summary",
    ]
    rec_df = pd.DataFrame(rows, columns=columns)
    if not rec_df.empty:
        rec_df = rec_df.sort_values("estimated_monthly_savings_usd", ascending=False).reset_index(drop=True)

    total_monthly = float(rec_df["estimated_monthly_savings_usd"].sum()) if not rec_df.empty else 0.0
    infra_monthly = (
        float(rec_df.loc[rec_df["savings_type"] == "Cloud Cost Reduction", "estimated_monthly_savings_usd"].sum())
        if not rec_df.empty
        else 0.0
    )
    pricing_recovery = (
        float(rec_df.loc[rec_df["savings_type"] == "Margin Recovery", "estimated_monthly_savings_usd"].sum())
        if not rec_df.empty
        else 0.0
    )
    by_category = (
        rec_df.groupby("category")["estimated_monthly_savings_usd"].sum().round(2).to_dict()
        if not rec_df.empty
        else {}
    )
    summary = {
        "infra_monthly_savings_usd": round(infra_monthly, 2),
        "infra_annualized_savings_usd": round(infra_monthly * 12.0, 2),
        "pricing_margin_recovery_usd": round(pricing_recovery, 2),
        "total_monthly_savings_usd": round(total_monthly, 2),
        "annualized_savings_usd": round(total_monthly * 12.0, 2),
        "recommendation_count": int(len(rec_df)),
        "savings_by_category": by_category,
    }
    return rec_df, summary
