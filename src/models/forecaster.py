from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.config import DEFAULT_MONTHLY_BUDGET_USD, RANDOM_SEED


def build_daily_spend_series(costs: pd.DataFrame, telemetry: pd.DataFrame | None = None) -> pd.DataFrame:
    daily = (
        costs.groupby("usage_date", as_index=False)["effective_cost_usd"]
        .sum()
        .rename(columns={"effective_cost_usd": "daily_spend_usd"})
    )
    if telemetry is not None:
        tel_daily = telemetry.groupby("usage_date", as_index=False).agg(
            api_requests=("api_requests", "sum"),
            active_users_dau=("active_users_dau", "sum"),
        )
        daily = daily.merge(tel_daily, on="usage_date", how="left")

    daily["usage_dt"] = pd.to_datetime(daily["usage_date"])
    daily = daily.sort_values("usage_dt").reset_index(drop=True)
    daily["day_of_week"] = daily["usage_dt"].dt.weekday
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)
    daily["day_index"] = np.arange(len(daily), dtype=int)
    return daily.drop(columns=["usage_dt"])


def forecast_seasonal_naive(train_y: np.ndarray, horizon: int = 30) -> np.ndarray:
    last_week = train_y[-7:]
    reps = int(math.ceil(horizon / len(last_week)))
    return np.tile(last_week, reps)[:horizon].astype(float)


def forecast_holt_winters(train_y: np.ndarray, horizon: int = 30) -> np.ndarray:
    model = ExponentialSmoothing(
        train_y.astype(float),
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=7,
        initialization_method="estimated",
    )
    fitted = model.fit(optimized=True)
    preds = fitted.forecast(horizon)
    return np.maximum(0.0, np.asarray(preds, dtype=float))


def _make_lag_frame(values: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    s = pd.Series(values, dtype=float)
    df = pd.DataFrame(
        {
            "y": s,
            "lag_1": s.shift(1),
            "lag_7": s.shift(7),
            "lag_14": s.shift(14),
            "rolling_7d_mean": s.shift(1).rolling(7).mean(),
            "rolling_14d_mean": s.shift(1).rolling(14).mean(),
            "day_of_week": dates.weekday,
            "is_weekend": (dates.weekday >= 5).astype(int),
            "day_index": np.arange(len(values), dtype=int),
        }
    )
    return df.dropna().reset_index(drop=True)


def forecast_hist_gbr(train_series_df: pd.DataFrame, horizon: int = 30) -> np.ndarray:
    feature_cols = [
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_7d_mean",
        "rolling_14d_mean",
        "day_of_week",
        "is_weekend",
        "day_index",
    ]
    history = list(train_series_df["daily_spend_usd"].to_numpy(dtype=float))
    dates = pd.to_datetime(train_series_df["usage_date"])
    train_frame = _make_lag_frame(np.array(history), pd.DatetimeIndex(dates))

    model = HistGradientBoostingRegressor(
        max_depth=4,
        learning_rate=0.05,
        max_iter=150,
        random_state=RANDOM_SEED,
    )
    model.fit(train_frame[feature_cols], train_frame["y"])

    last_date = dates.max()
    preds = []
    for step in range(1, horizon + 1):
        fut_date = last_date + pd.Timedelta(days=step)
        row = pd.DataFrame(
            [
                {
                    "lag_1": history[-1],
                    "lag_7": history[-7],
                    "lag_14": history[-14],
                    "rolling_7d_mean": float(np.mean(history[-7:])),
                    "rolling_14d_mean": float(np.mean(history[-14:])),
                    "day_of_week": fut_date.weekday(),
                    "is_weekend": int(fut_date.weekday() >= 5),
                    "day_index": len(history),
                }
            ]
        )
        pred = max(0.0, float(model.predict(row[feature_cols])[0]))
        preds.append(pred)
        history.append(pred)
    return np.array(preds, dtype=float)


def run_forecast_backtest(daily_df: pd.DataFrame, horizon: int = 30) -> tuple[pd.DataFrame, dict[str, float]]:
    if len(daily_df) <= horizon + 21:
        raise ValueError("Need more historical days than horizon + 21 for backtesting.")

    train_df = daily_df.iloc[:-horizon].reset_index(drop=True)
    test_df = daily_df.iloc[-horizon:].reset_index(drop=True)
    train_y = train_df["daily_spend_usd"].to_numpy(dtype=float)
    actual_y = test_df["daily_spend_usd"].to_numpy(dtype=float)

    naive_pred = forecast_seasonal_naive(train_y, horizon=horizon)
    hw_pred = forecast_holt_winters(train_y, horizon=horizon)
    gbr_pred = forecast_hist_gbr(train_df, horizon=horizon)

    backtest = pd.DataFrame(
        {
            "usage_date": test_df["usage_date"],
            "actual_usd": np.round(actual_y, 2),
            "seasonal_naive_usd": np.round(naive_pred, 2),
            "holt_winters_usd": np.round(hw_pred, 2),
            "hist_gbr_usd": np.round(gbr_pred, 2),
        }
    )
    resid_stds = {
        "seasonal_naive": float(np.std(actual_y - naive_pred, ddof=1)),
        "holt_winters": float(np.std(actual_y - hw_pred, ddof=1)),
        "hist_gbr": float(np.std(actual_y - gbr_pred, ddof=1)),
    }
    return backtest, resid_stds


def _predict_with_model(series_df: pd.DataFrame, model_name: str, horizon: int) -> np.ndarray:
    if model_name == "seasonal_naive":
        return forecast_seasonal_naive(series_df["daily_spend_usd"].to_numpy(dtype=float), horizon=horizon)
    if model_name == "holt_winters":
        return forecast_holt_winters(series_df["daily_spend_usd"].to_numpy(dtype=float), horizon=horizon)
    if model_name == "hist_gbr":
        return forecast_hist_gbr(series_df, horizon=horizon)
    raise ValueError(f"Unknown forecast model: {model_name}")


def _single_model_resid_std(daily_df: pd.DataFrame, model_name: str, horizon: int) -> float:
    if len(daily_df) <= horizon + 21:
        raise ValueError("Need more historical days than horizon + 21 for residual estimation.")
    train_df = daily_df.iloc[:-horizon].reset_index(drop=True)
    test_df = daily_df.iloc[-horizon:].reset_index(drop=True)
    actual_y = test_df["daily_spend_usd"].to_numpy(dtype=float)
    pred_y = _predict_with_model(train_df, model_name, horizon)
    return float(np.std(actual_y - pred_y, ddof=1))


def forecast_next_30_days(
    daily_df: pd.DataFrame,
    model_name: str = "holt_winters",
    horizon: int = 30,
    monthly_budget_usd: float = DEFAULT_MONTHLY_BUDGET_USD,
    resid_std: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_sigma = resid_std if resid_std is not None else _single_model_resid_std(daily_df, model_name, horizon)
    sigma = max(float(raw_sigma), 1.0)
    preds = _predict_with_model(daily_df, model_name, horizon)

    step_sigmas = sigma * np.sqrt(1.0 + 0.04 * np.arange(horizon, dtype=float))
    last_date = pd.to_datetime(daily_df["usage_date"]).max()
    future_dates = [(last_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, horizon + 1)]

    forecast_df = pd.DataFrame(
        {
            "usage_date": future_dates,
            "predicted_spend_usd": np.round(preds, 2),
            "lower_80_usd": np.round(np.maximum(0.0, preds - 1.2816 * step_sigmas), 2),
            "upper_80_usd": np.round(preds + 1.2816 * step_sigmas, 2),
            "lower_95_usd": np.round(np.maximum(0.0, preds - 1.96 * step_sigmas), 2),
            "upper_95_usd": np.round(preds + 1.96 * step_sigmas, 2),
        }
    )

    projected_total = float(preds.sum())
    total_sigma = float(np.sqrt(np.sum(step_sigmas**2)))
    z_score = (projected_total - monthly_budget_usd) / max(total_sigma, 1e-6)
    breach_prob = 0.5 * (1.0 + math.erf(z_score / math.sqrt(2.0))) * 100.0

    summary = {
        "model_used": model_name,
        "horizon_days": horizon,
        "projected_30d_total_usd": round(projected_total, 2),
        "monthly_budget_usd": round(monthly_budget_usd, 2),
        "variance_to_budget_usd": round(projected_total - monthly_budget_usd, 2),
        "budget_breach_probability_pct": round(float(np.clip(breach_prob, 0.0, 100.0)), 2),
        "daily_residual_std_usd": round(sigma, 2),
    }
    return forecast_df, summary
