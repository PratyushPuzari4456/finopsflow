import pytest

from src.analytics.optimizer import generate_optimization_recommendations
from src.pipeline.warehouse import build_warehouse


def test_optimizer_detects_all_categories(tmp_path):
    tables, _ = build_warehouse(
        db_path=tmp_path / "opt.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    rec_df, summary = generate_optimization_recommendations(
        costs=tables["fact_cloud_costs_focus"],
        allocated_df=tables["mart_unit_economics"],
        revenue=tables["fact_revenue_daily"],
        tenants=tables["dim_tenants"],
    )

    assert not rec_df.empty
    categories = set(rec_df["category"])
    assert {"Right-Sizing", "Orphaned Storage", "Commitment Coverage", "Pricing Alignment"}.issubset(categories)
    assert (rec_df["estimated_monthly_savings_usd"] > 0).all()
    assert rec_df["estimated_monthly_savings_usd"].is_monotonic_decreasing

    assert summary["recommendation_count"] == len(rec_df)
    assert summary["total_monthly_savings_usd"] == pytest.approx(
        rec_df["estimated_monthly_savings_usd"].sum(), rel=1e-4
    )
    assert summary["annualized_savings_usd"] == pytest.approx(
        summary["total_monthly_savings_usd"] * 12.0, rel=1e-4
    )


def test_optimizer_separates_infra_and_margin_recovery(tmp_path):
    from src.config import DEFAULT_MONTHLY_BUDGET_USD

    assert DEFAULT_MONTHLY_BUDGET_USD == 35000.0

    tables, _ = build_warehouse(
        db_path=tmp_path / "opt_sep.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    rec_df, summary = generate_optimization_recommendations(
        costs=tables["fact_cloud_costs_focus"],
        allocated_df=tables["mart_unit_economics"],
        revenue=tables["fact_revenue_daily"],
        tenants=tables["dim_tenants"],
    )

    assert set(rec_df["savings_type"]) == {"Cloud Cost Reduction", "Margin Recovery"}
    assert summary["infra_monthly_savings_usd"] > 0
    assert summary["pricing_margin_recovery_usd"] > 0
    assert summary["infra_annualized_savings_usd"] == pytest.approx(
        summary["infra_monthly_savings_usd"] * 12.0, rel=1e-4
    )
    assert summary["infra_monthly_savings_usd"] + summary["pricing_margin_recovery_usd"] == pytest.approx(
        summary["total_monthly_savings_usd"], rel=1e-4
    )


def test_commitment_excludes_rightsized_waste(tmp_path):
    import numpy as np

    from src.config import COMMITMENT_SAVINGS_FACTOR

    tables, _ = build_warehouse(
        db_path=tmp_path / "opt_nodup.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    costs = tables["fact_cloud_costs_focus"]
    rec_df, _ = generate_optimization_recommendations(
        costs=costs,
        allocated_df=tables["mart_unit_economics"],
        revenue=tables["fact_revenue_daily"],
        tenants=tables["dim_tenants"],
    )

    od_compute = costs[
        (costs["service_category"] == "Compute") & (costs["pricing_category"] == "On-Demand")
    ]
    daily_od = od_compute.groupby(["provider_name", "usage_date"], as_index=False)["effective_cost_usd"].sum()
    commit_rows = rec_df[rec_df["category"] == "Commitment Coverage"].set_index("provider_name")

    for provider in ("AWS", "GCP"):
        p15_naive = float(np.percentile(daily_od.loc[daily_od["provider_name"] == provider, "effective_cost_usd"], 15))
        naive_savings = p15_naive * 30.0 * COMMITMENT_SAVINGS_FACTOR
        assert float(commit_rows.loc[provider, "estimated_monthly_savings_usd"]) < naive_savings

