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
