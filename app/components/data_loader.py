from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import AUDIT_PATH, DB_PATH, RAW_DIR
from src.pipeline.allocator import allocate_cloud_costs
from src.pipeline.warehouse import build_warehouse


def load_finops_dataset(
    allocation_mode: str = "telemetry",
    db_path: Path = DB_PATH,
    raw_dir: Path = RAW_DIR,
    audit_path: Path = AUDIT_PATH,
) -> dict[str, Any]:
    tables, audit = build_warehouse(
        db_path=db_path,
        raw_dir=raw_dir,
        audit_path=audit_path,
        allocation_mode=allocation_mode,
    )
    return {
        "costs": tables["fact_cloud_costs_focus"],
        "services": tables["dim_services"],
        "tenants": tables["dim_tenants"],
        "features": tables["dim_features"],
        "telemetry": tables["fact_product_telemetry"],
        "revenue": tables["fact_revenue_daily"],
        "anomalies_gt": tables["anomaly_ground_truth"],
        "allocated": tables["mart_unit_economics"],
        "audit": audit,
        "allocation_mode": allocation_mode,
    }


def apply_global_filters(
    bundle: dict[str, Any],
    start_date: str,
    end_date: str,
    providers: list[str],
    tiers: list[str],
) -> dict[str, Any]:
    costs = bundle["costs"]
    telemetry = bundle["telemetry"]
    revenue = bundle["revenue"]
    tenants = bundle["tenants"]

    date_cost_mask = (costs["usage_date"] >= start_date) & (costs["usage_date"] <= end_date)
    filtered_costs = costs.loc[date_cost_mask & costs["provider_name"].isin(providers)].copy()

    filtered_tel_all = telemetry.loc[
        (telemetry["usage_date"] >= start_date) & (telemetry["usage_date"] <= end_date)
    ].copy()
    filtered_rev_all = revenue.loc[
        (revenue["revenue_date"] >= start_date) & (revenue["revenue_date"] <= end_date)
    ].copy()

    all_providers = set(costs["provider_name"].unique())
    is_provider_subset = set(providers) != all_providers

    if is_provider_subset and not filtered_costs.empty and not filtered_tel_all.empty:
        allocated_all = allocate_cloud_costs(
            costs=filtered_costs,
            telemetry=filtered_tel_all,
            revenue=filtered_rev_all,
            mode=bundle["allocation_mode"],
        )
    else:
        alloc = bundle["allocated"]
        allocated_all = alloc.loc[(alloc["usage_date"] >= start_date) & (alloc["usage_date"] <= end_date)].copy()

    tier_set = set(tiers)
    tenant_tier_map = tenants.set_index("tenant_id")["plan_tier"].to_dict()

    filtered_alloc = allocated_all.loc[allocated_all["plan_tier"].isin(tier_set)].copy()
    filtered_rev = filtered_rev_all.loc[filtered_rev_all["plan_tier"].isin(tier_set)].copy()
    tel_tiers = filtered_tel_all["tenant_id"].map(tenant_tier_map)
    filtered_tel = filtered_tel_all.loc[tel_tiers.isin(tier_set)].copy()

    return {
        "costs": filtered_costs.reset_index(drop=True),
        "services": bundle["services"],
        "tenants": tenants,
        "features": bundle["features"],
        "telemetry": filtered_tel.reset_index(drop=True),
        "revenue": filtered_rev.reset_index(drop=True),
        "anomalies_gt": bundle["anomalies_gt"],
        "allocated": filtered_alloc.reset_index(drop=True),
        "audit": bundle["audit"],
        "allocation_mode": bundle["allocation_mode"],
    }
