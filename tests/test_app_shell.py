import math
import py_compile
from pathlib import Path

import plotly.graph_objects as go
import pytest

from app.components.data_loader import apply_global_filters, load_finops_dataset
from app.components.theme import apply_chart_style, format_currency, format_pct


def test_load_and_filter_by_date_and_provider(tmp_path):
    bundle = load_finops_dataset(
        allocation_mode="telemetry",
        db_path=tmp_path / "shell.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    all_dates = sorted(bundle["costs"]["usage_date"].unique())
    start_dt, end_dt = all_dates[10], all_dates[40]

    filtered = apply_global_filters(
        bundle=bundle,
        start_date=start_dt,
        end_date=end_dt,
        providers=["AWS"],
        tiers=["Free", "Starter", "Growth", "Enterprise"],
    )

    assert set(filtered["costs"]["provider_name"]) == {"AWS"}
    assert filtered["costs"]["usage_date"].min() >= start_dt
    assert filtered["costs"]["usage_date"].max() <= end_dt
    assert filtered["allocated"]["total_allocated_cogs_usd"].sum() == pytest.approx(
        filtered["costs"]["effective_cost_usd"].sum(), rel=1e-4
    )


def test_tier_filter_does_not_inflate_shared_costs(tmp_path):
    bundle = load_finops_dataset(
        allocation_mode="telemetry",
        db_path=tmp_path / "tier.duckdb",
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    all_dates = sorted(bundle["costs"]["usage_date"].unique())
    ent_expected = float(
        bundle["allocated"].loc[
            bundle["allocated"]["plan_tier"] == "Enterprise",
            "total_allocated_cogs_usd",
        ].sum()
    )

    filtered = apply_global_filters(
        bundle=bundle,
        start_date=all_dates[0],
        end_date=all_dates[-1],
        providers=["AWS", "GCP", "Azure"],
        tiers=["Enterprise"],
    )

    assert set(filtered["allocated"]["plan_tier"]) == {"Enterprise"}
    assert set(filtered["revenue"]["plan_tier"]) == {"Enterprise"}
    assert float(filtered["allocated"]["total_allocated_cogs_usd"].sum()) == pytest.approx(
        ent_expected, rel=1e-4
    )


def test_theme_helpers_and_formatting():
    fig = go.Figure(data=[go.Bar(x=["AWS", "GCP"], y=[100, 80])])
    styled = apply_chart_style(fig, title="Test Spend", height=420)
    assert isinstance(styled, go.Figure)
    assert styled.layout.height == 420
    assert styled.layout.title.text == "Test Spend"

    assert format_currency(190066.97) == "$190,067"
    assert format_currency(-851.44) == "-$851.44"
    assert format_currency(45.62) == "$45.62"
    assert format_currency(math.nan) == "N/A"
    assert format_pct(74.7123) == "74.71%"
    assert format_pct(math.nan) == "N/A"
    assert format_pct(None) == "N/A"


def test_app_main_compiles_cleanly():
    app_path = Path("app/main.py")
    py_compile.compile(str(app_path), doraise=True)
