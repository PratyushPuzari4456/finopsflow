from __future__ import annotations

import math

import plotly.graph_objects as go

PROVIDER_COLORS = {
    "AWS": "#FF9900",
    "GCP": "#4285F4",
    "Azure": "#0078D4",
}

TIER_COLORS = {
    "Free": "#94A3B8",
    "Starter": "#F59E0B",
    "Growth": "#10B981",
    "Enterprise": "#2563EB",
}

ACCENT_COLOR = "#0F766E"
ALERT_COLOR = "#DC2626"
MUTED_COLOR = "#64748B"


def apply_chart_style(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.0, "font": {"size": 16, "color": "#0F172A"}} if title else None,
        height=height,
        margin={"l": 40, "r": 24, "t": 48, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        xaxis={"showgrid": False, "zeroline": False},
        yaxis={"showgrid": True, "gridcolor": "#E2E8F0", "zeroline": False},
        hovermode="x unified",
    )
    return fig


def format_currency(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val >= 1000.0:
        return f"{sign}${abs_val:,.0f}"
    return f"{sign}${abs_val:,.2f}"


def format_pct(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    return f"{value:.2f}%"
