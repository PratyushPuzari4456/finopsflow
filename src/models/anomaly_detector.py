from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import STL

from src.config import RANDOM_SEED


def prepare_service_daily_features(costs: pd.DataFrame, telemetry: pd.DataFrame) -> pd.DataFrame:
    daily_cost = (
        costs.groupby(["usage_date", "provider_name", "service_name"], as_index=False)["effective_cost_usd"]
        .sum()
        .rename(columns={"effective_cost_usd": "daily_spend_usd"})
    )
    daily_req = (
        telemetry.groupby("usage_date", as_index=False)["api_requests"]
        .sum()
        .rename(columns={"api_requests": "platform_api_requests"})
    )

    df = daily_cost.merge(daily_req, on="usage_date", how="left")
    df["platform_api_requests"] = df["platform_api_requests"].fillna(1.0).clip(lower=1.0)
    df["cost_per_1k_req"] = df["daily_spend_usd"] / (df["platform_api_requests"] / 1000.0)
    df["usage_dt"] = pd.to_datetime(df["usage_date"])
    df["day_of_week"] = df["usage_dt"].dt.weekday
    df = df.sort_values(["provider_name", "service_name", "usage_dt"]).reset_index(drop=True)

    grp_spend = df.groupby(["provider_name", "service_name"])["daily_spend_usd"]
    shifted_spend = grp_spend.shift(1)

    df["rolling_7d_mean"] = shifted_spend.groupby([df["provider_name"], df["service_name"]]).transform(
        lambda s: s.rolling(window=7, min_periods=3).mean()
    )
    df["rolling_7d_median"] = shifted_spend.groupby([df["provider_name"], df["service_name"]]).transform(
        lambda s: s.rolling(window=7, min_periods=3).median()
    )
    df["rolling_7d_std"] = shifted_spend.groupby([df["provider_name"], df["service_name"]]).transform(
        lambda s: s.rolling(window=7, min_periods=3).std()
    )
    df["rolling_7d_mad"] = shifted_spend.groupby([df["provider_name"], df["service_name"]]).transform(
        lambda s: s.rolling(window=7, min_periods=3).apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    )

    prev_1d = grp_spend.shift(1)
    prev_7d = grp_spend.shift(7)
    df["dod_pct_change"] = ((df["daily_spend_usd"] - prev_1d) / prev_1d.replace(0, np.nan)).fillna(0.0)
    df["wow_pct_change"] = ((df["daily_spend_usd"] - prev_7d) / prev_7d.replace(0, np.nan)).fillna(0.0)

    df["rolling_7d_median"] = df["rolling_7d_median"].fillna(df["daily_spend_usd"])
    df["rolling_7d_mean"] = df["rolling_7d_mean"].fillna(df["daily_spend_usd"])
    df["rolling_7d_std"] = df["rolling_7d_std"].fillna(0.0)
    df["rolling_7d_mad"] = df["rolling_7d_mad"].fillna(0.0)

    df["spend_to_median_ratio"] = (df["daily_spend_usd"] / df["rolling_7d_median"].clip(lower=1e-6)).clip(upper=20.0)

    shifted_cp = df.groupby(["provider_name", "service_name"])["cost_per_1k_req"].shift(1)
    rolling_cp_med = shifted_cp.groupby([df["provider_name"], df["service_name"]]).transform(
        lambda s: s.rolling(window=7, min_periods=3).median()
    )
    rolling_cp_med = rolling_cp_med.fillna(df["cost_per_1k_req"]).clip(lower=1e-9)
    df["cp1kr_ratio"] = (df["cost_per_1k_req"] / rolling_cp_med).clip(upper=20.0)

    return df.drop(columns=["usage_dt"])


def detect_modified_zscore(feat_df: pd.DataFrame, threshold: float = 3.5) -> tuple[pd.Series, pd.Series]:
    scale = np.maximum(feat_df["rolling_7d_mad"], 0.05 * feat_df["rolling_7d_median"].clip(lower=1.0))
    raw_z = 0.6745 * (feat_df["daily_spend_usd"] - feat_df["rolling_7d_median"]) / scale
    score = pd.Series(np.maximum(0.0, raw_z), index=feat_df.index, name="modified_zscore_score")
    flags = (score >= threshold) & (feat_df["spend_to_median_ratio"] >= 1.45)
    return flags.rename("modified_zscore_flag"), score


def detect_stl_residuals(feat_df: pd.DataFrame, threshold: float = 4.5) -> tuple[pd.Series, pd.Series]:
    scores = np.zeros(len(feat_df), dtype=float)
    for _, grp in feat_df.groupby(["provider_name", "service_name"]):
        idx = grp.index.to_numpy()
        series = grp["daily_spend_usd"].to_numpy(dtype=float)
        if len(series) < 21:
            continue
        stl = STL(series, period=7, robust=True).fit()
        resid = stl.resid
        mad = float(np.median(np.abs(resid - np.median(resid))))
        denom = max(1.4826 * mad, 0.05 * float(np.median(series)), 1e-6)
        scores[idx] = np.maximum(0.0, resid / denom)

    score_series = pd.Series(scores, index=feat_df.index, name="stl_residual_score")
    flags = (score_series >= threshold) & (feat_df["spend_to_median_ratio"] >= 1.45)
    return flags.rename("stl_residual_flag"), score_series


def detect_isolation_forest(feat_df: pd.DataFrame, contamination: float = 0.012) -> tuple[pd.Series, pd.Series]:
    feature_cols = ["spend_to_median_ratio", "dod_pct_change", "wow_pct_change", "cp1kr_ratio"]
    x_mat = feat_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x_scaled = StandardScaler().fit_transform(x_mat)

    model = IsolationForest(n_estimators=150, contamination=contamination, random_state=RANDOM_SEED)
    preds = model.fit_predict(x_scaled)
    raw_score = -model.decision_function(x_scaled)

    # Suppress non-spike anomalies so downward weekend dips are not scored as cost spikes
    adjusted_score = np.where(feat_df["spend_to_median_ratio"] >= 1.25, raw_score, raw_score - 0.5)
    score_series = pd.Series(adjusted_score, index=feat_df.index, name="isolation_forest_score")
    flags = (preds == -1) & (feat_df["spend_to_median_ratio"] >= 1.40)
    return flags.rename("isolation_forest_flag"), score_series


def run_anomaly_detection(costs: pd.DataFrame, telemetry: pd.DataFrame) -> pd.DataFrame:
    feat_df = prepare_service_daily_features(costs, telemetry)

    z_flag, z_score = detect_modified_zscore(feat_df)
    stl_flag, stl_score = detect_stl_residuals(feat_df)
    iso_flag, iso_score = detect_isolation_forest(feat_df)

    out = feat_df.copy()
    out["modified_zscore_flag"] = z_flag.astype(bool)
    out["modified_zscore_score"] = z_score.round(4)
    out["stl_residual_flag"] = stl_flag.astype(bool)
    out["stl_residual_score"] = stl_score.round(4)
    out["isolation_forest_flag"] = iso_flag.astype(bool)
    out["isolation_forest_score"] = iso_score.round(4)
    out["consensus_votes"] = (
        out["modified_zscore_flag"].astype(int)
        + out["stl_residual_flag"].astype(int)
        + out["isolation_forest_flag"].astype(int)
    )
    return out


def attribute_anomaly_root_cause(
    costs: pd.DataFrame,
    flagged_df: pd.DataFrame,
    flag_col: str = "stl_residual_flag",
) -> pd.DataFrame:
    spikes = flagged_df[flagged_df[flag_col]].copy()
    columns = [
        "usage_date",
        "provider_name",
        "service_name",
        "actual_spend_usd",
        "expected_spend_usd",
        "excess_spend_usd",
        "consensus_votes",
        "top_resource_id",
        "top_feature_id",
        "top_tenant_id",
        "top_contributor_spend_usd",
    ]
    if spikes.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for s in spikes.itertuples(index=False):
        subset = costs[
            (costs["usage_date"] == s.usage_date)
            & (costs["provider_name"] == s.provider_name)
            & (costs["service_name"] == s.service_name)
        ]
        if subset.empty:
            continue
        top = subset.sort_values("effective_cost_usd", ascending=False).iloc[0]
        expected = float(s.rolling_7d_median)
        actual = float(s.daily_spend_usd)
        rows.append(
            {
                "usage_date": s.usage_date,
                "provider_name": s.provider_name,
                "service_name": s.service_name,
                "actual_spend_usd": round(actual, 2),
                "expected_spend_usd": round(expected, 2),
                "excess_spend_usd": round(max(0.0, actual - expected), 2),
                "consensus_votes": int(s.consensus_votes),
                "top_resource_id": str(top["resource_id"]),
                "top_feature_id": str(top["feature_id"]),
                "top_tenant_id": str(top["tenant_id"]),
                "top_contributor_spend_usd": round(float(top["effective_cost_usd"]), 2),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("excess_spend_usd", ascending=False).reset_index(drop=True)
