from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from app.components.data_loader import apply_global_filters, load_finops_dataset
from app.components.theme import format_currency, format_pct
from src.analytics.kpi_engine import compute_executive_kpis
from src.config import DEFAULT_MONTHLY_BUDGET_USD

TIER_ORDER = ["Free", "Starter", "Growth", "Enterprise"]


@st.cache_data(show_spinner="Loading FinOpsFlow warehouse...")
def get_dataset(allocation_mode: str) -> dict:
    return load_finops_dataset(allocation_mode=allocation_mode)


def main() -> None:
    st.set_page_config(page_title="FinOpsFlow", layout="wide")
    st.title("FinOpsFlow")
    st.caption("Multi-cloud cost intelligence and SaaS unit economics")

    with st.sidebar:
        st.header("Filters")
        allocation_mode = st.selectbox(
            "Shared Cost Allocation Mode",
            options=["telemetry", "even", "revenue"],
            index=0,
        )
        bundle = get_dataset(allocation_mode)

        all_dates = pd.to_datetime(bundle["costs"]["usage_date"])
        min_dt = all_dates.min().date()
        max_dt = all_dates.max().date()
        date_range = st.date_input(
            "Date Range",
            value=(min_dt, max_dt),
            min_value=min_dt,
            max_value=max_dt,
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_dt, end_dt = date_range
        else:
            start_dt, end_dt = min_dt, max_dt

        available_providers = sorted(bundle["costs"]["provider_name"].unique().tolist())
        providers = st.multiselect(
            "Cloud Providers",
            options=available_providers,
            default=available_providers,
        )

        tiers = st.multiselect(
            "Customer Plan Tiers",
            options=TIER_ORDER,
            default=TIER_ORDER,
        )

        monthly_budget = st.number_input(
            "Monthly Budget (USD)",
            min_value=1000.0,
            value=float(DEFAULT_MONTHLY_BUDGET_USD),
            step=1000.0,
        )

    if not providers or not tiers:
        st.warning("Select at least one cloud provider and one customer plan tier.")
        st.stop()

    filtered = apply_global_filters(
        bundle=bundle,
        start_date=start_dt.strftime("%Y-%m-%d"),
        end_date=end_dt.strftime("%Y-%m-%d"),
        providers=providers,
        tiers=tiers,
    )

    kpis = compute_executive_kpis(
        costs=filtered["costs"],
        allocated_df=filtered["allocated"],
        revenue=filtered["revenue"],
        telemetry=filtered["telemetry"],
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Effective Cloud Spend", format_currency(kpis["total_effective_usd"]))
    c2.metric("Cloud Gross Margin", format_pct(kpis["cloud_gross_margin_pct"]))
    c3.metric("Tag Coverage", format_pct(kpis["tag_coverage_pct"]))
    c4.metric("Margin-Negative Tenants", f"{kpis['margin_negative_paying_tenants']}")

    st.divider()

    tabs = st.tabs(
        [
            "Overview",
            "Multi-Cloud & Tags",
            "Unit Economics",
            "Anomaly Radar",
            "Forecast & What-If",
            "Savings & ML Models",
        ]
    )

    with tabs[0]:
        st.subheader("Executive FinOps Overview")
        st.info(
            f"Monthly budget target: {format_currency(monthly_budget)}. "
            "Full overview visuals and Sankey cost flow are scheduled next."
        )
        st.dataframe(filtered["costs"].head(10), use_container_width=True)

    with tabs[1]:
        st.subheader("Multi-Cloud Spend & Tag Hygiene")
        st.metric("Untagged Spend", format_currency(kpis["untagged_spend_usd"]))
        st.info("Provider breakdown, region mix, and team tag hygiene views are scheduled next.")

    with tabs[2]:
        st.subheader("Unit Economics & Tenant Profitability")
        st.metric("Cost per 1k API Requests", f"${kpis['cost_per_1k_requests_usd']:.4f}")
        st.info("Tier profitability, quadrant scatter, and feature unit costs are scheduled next.")

    with tabs[3]:
        st.subheader("Anomaly Radar & Root-Cause Diagnostics")
        st.metric("Labeled Incidents in Dataset", f"{len(filtered['anomalies_gt'])}")
        st.info("Anomaly timeline, model selector, and root-cause drilldown are scheduled next.")

    with tabs[4]:
        st.subheader("30-Day Spend Forecast & What-If Simulator")
        st.metric("Monthly Budget Target", format_currency(monthly_budget))
        st.info("Forecast fan chart and interactive growth/right-sizing sliders are scheduled next.")

    with tabs[5]:
        st.subheader("Optimization Savings & ML Leaderboard")
        audit_status = "Passed" if filtered["audit"]["all_checks_passed"] else "Issues Found"
        st.metric("Data Quality Audit", audit_status)
        st.info("Savings table, CSV export, and ML evaluation benchmarks are scheduled next.")


if __name__ == "__main__":
    main()
