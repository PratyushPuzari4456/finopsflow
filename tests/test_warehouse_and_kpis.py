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
        features=tables["dim_features"],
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
