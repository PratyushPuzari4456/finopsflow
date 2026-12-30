import pytest

from src.analytics.kpi_engine import (
    compute_executive_kpis,
    compute_feature_unit_economics,
    compute_tenant_profitability,
    compute_tier_unit_economics,
    compute_wow_service_variance,
)
from src.pipeline.allocator import allocate_cloud_costs
from src.pipeline.warehouse import build_warehouse, query_df


def test_warehouse_and_gold_views(tmp_path):
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "finops.duckdb"
    audit_path = tmp_path / "audit.json"

    tables, audit = build_warehouse(db_path=db_path, raw_dir=raw_dir, audit_path=audit_path)
    assert audit["all_checks_passed"] is True
    assert db_path.exists()

    monthly = query_df("SELECT * FROM gold_monthly_finops_summary", db_path=db_path)
    assert len(monthly) >= 18
    assert set(monthly["provider_name"]) == {"AWS", "GCP", "Azure"}

    daily = query_df("SELECT * FROM gold_daily_service_spend LIMIT 20", db_path=db_path)
    assert "rolling_7d_avg_usd" in daily.columns
    assert "dod_delta_usd" in daily.columns

    hygiene = query_df("SELECT * FROM gold_tag_hygiene_by_team", db_path=db_path)
    assert float(hygiene["untagged_cost_usd"].sum()) > 0

    mart_count = query_df("SELECT COUNT(*) AS n FROM mart_unit_economics", db_path=db_path)["n"].iloc[0]
    assert mart_count == len(tables["mart_unit_economics"])


@pytest.mark.parametrize("mode", ["telemetry", "even", "revenue"])
def test_cost_and_revenue_conservation(tmp_path, mode):
    tables, _ = build_warehouse(
        db_path=tmp_path / f"db_{mode}.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / f"audit_{mode}.json",
        allocation_mode=mode,
    )
    costs = tables["fact_cloud_costs_focus"]
    revenue = tables["fact_revenue_daily"]
    allocated = allocate_cloud_costs(
        costs=costs,
        telemetry=tables["fact_product_telemetry"],
        revenue=revenue,
        mode=mode,
    )

    assert allocated["total_allocated_cogs_usd"].sum() == pytest.approx(
        costs["effective_cost_usd"].sum(), rel=1e-4
    )
    assert allocated["allocated_revenue_usd"].sum() == pytest.approx(
        revenue["recognized_revenue_usd"].sum(), rel=1e-4
    )


def test_unit_economics_kpis_and_whale_detection(tmp_path):
    tables, _ = build_warehouse(
        db_path=tmp_path / "ue.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    kpis = compute_executive_kpis(
        tables["fact_cloud_costs_focus"],
        tables["mart_unit_economics"],
        tables["fact_revenue_daily"],
        tables["fact_product_telemetry"],
    )
    assert kpis["total_effective_usd"] > 0
    assert kpis["total_revenue_usd"] > kpis["total_cloud_cogs_usd"]
    assert 0 < kpis["cloud_gross_margin_pct"] < 100
    assert kpis["whale_alert_tenants"] >= 1

    tier_df = compute_tier_unit_economics(tables["mart_unit_economics"], tables["fact_revenue_daily"])
    assert list(tier_df["plan_tier"]) == ["Free", "Starter", "Growth", "Enterprise"]

    feat_df = compute_feature_unit_economics(tables["mart_unit_economics"], tables["dim_features"])
    assert len(feat_df) == 4
    assert (feat_df["cost_per_1k_requests_usd"] > 0).all()

    tenant_df = compute_tenant_profitability(
        tables["mart_unit_economics"], tables["fact_revenue_daily"], tables["dim_tenants"]
    )
    assert len(tenant_df) == 60
    assert "tenant_name" in tenant_df.columns

    wow = compute_wow_service_variance(tables["fact_cloud_costs_focus"])
    assert len(wow) > 0


def test_allocator_preserves_zero_telemetry_direct_costs(tmp_path):
    tables, _ = build_warehouse(
        db_path=tmp_path / "zero_tel.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    costs = tables["fact_cloud_costs_focus"]
    telemetry = tables["fact_product_telemetry"]
    revenue = tables["fact_revenue_daily"]

    direct_sample = costs[(costs["tenant_id"] != "unallocated") & (costs["feature_id"] != "unallocated")].iloc[0]
    drop_mask = (
        (telemetry["usage_date"] == direct_sample["usage_date"])
        & (telemetry["tenant_id"] == direct_sample["tenant_id"])
        & (telemetry["feature_id"] == direct_sample["feature_id"])
    )
    trimmed_tel = telemetry.loc[~drop_mask].copy()
    assert len(trimmed_tel) < len(telemetry)

    allocated = allocate_cloud_costs(costs=costs, telemetry=trimmed_tel, revenue=revenue)
    assert allocated["total_allocated_cogs_usd"].sum() == pytest.approx(
        costs["effective_cost_usd"].sum(), rel=1e-4
    )
    preserved = allocated[
        (allocated["usage_date"] == direct_sample["usage_date"])
        & (allocated["tenant_id"] == direct_sample["tenant_id"])
        & (allocated["feature_id"] == direct_sample["feature_id"])
    ]
    assert len(preserved) == 1
    assert preserved["direct_cloud_cost_usd"].iloc[0] > 0


def test_dau_deduplicated_across_features(tmp_path):
    tables, _ = build_warehouse(
        db_path=tmp_path / "dau.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    tel = tables["fact_product_telemetry"]
    alloc = tables["mart_unit_economics"]
    rev = tables["fact_revenue_daily"]
    costs = tables["fact_cloud_costs_focus"]

    expected_total_dau = float(tel.groupby(["usage_date", "tenant_id"])["active_users_dau"].max().sum())
    naive_sum_dau = float(tel["active_users_dau"].sum())
    assert expected_total_dau < naive_sum_dau / 3.0

    kpis = compute_executive_kpis(costs, alloc, rev, tel)
    assert kpis["cost_per_dau_usd"] == pytest.approx(
        alloc["total_allocated_cogs_usd"].sum() / expected_total_dau, abs=1e-4
    )

    tenant_df = compute_tenant_profitability(alloc, rev)
    assert float(tenant_df["active_users_dau"].sum()) == pytest.approx(expected_total_dau, rel=1e-6)


def test_kpi_zero_activity_no_inf_or_nan(tmp_path):
    import numpy as np

    tables, _ = build_warehouse(
        db_path=tmp_path / "zero_kpi.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    alloc = tables["mart_unit_economics"].copy()
    alloc["api_requests"] = 0
    alloc["active_users_dau"] = 0

    tier_df = compute_tier_unit_economics(alloc, tables["fact_revenue_daily"])
    feat_df = compute_feature_unit_economics(alloc, tables["dim_features"])

    for df in (tier_df, feat_df):
        assert np.isfinite(df["cost_per_1k_requests_usd"]).all()
        assert np.isfinite(df["cost_per_dau_usd"]).all()
        assert (df["cost_per_1k_requests_usd"] == 0.0).all()
        assert (df["cost_per_dau_usd"] == 0.0).all()

