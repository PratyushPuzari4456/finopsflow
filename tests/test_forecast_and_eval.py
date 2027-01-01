import json

import numpy as np

from src.models.evaluator import evaluate_forecast_models, run_full_model_evaluation
from src.models.forecaster import (
    build_daily_spend_series,
    forecast_next_30_days,
    run_forecast_backtest,
)
from src.pipeline.validator import run_stage1_pipeline


def test_forecast_backtest_and_future_intervals(tmp_path):
    cleaned, _ = run_stage1_pipeline(
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    daily_df = build_daily_spend_series(
        cleaned["fact_cloud_costs_focus"],
        cleaned["fact_product_telemetry"],
    )
    assert len(daily_df) == 180

    backtest_df, resid_stds = run_forecast_backtest(daily_df, horizon=30)
    assert len(backtest_df) == 30
    for col in ["seasonal_naive_usd", "holt_winters_usd", "hist_gbr_usd"]:
        assert np.isfinite(backtest_df[col]).all()
        assert (backtest_df[col] >= 0).all()
    assert all(v >= 0 for v in resid_stds.values())

    metrics = evaluate_forecast_models(backtest_df)
    assert metrics[0]["mape_pct"] < 30.0

    best_model = metrics[0]["model"]
    fut_df, summary = forecast_next_30_days(daily_df, model_name=best_model, horizon=30)
    assert len(fut_df) == 30
    assert fut_df["usage_date"].min() > daily_df["usage_date"].max()
    assert (fut_df["lower_95_usd"] <= fut_df["lower_80_usd"]).all()
    assert (fut_df["lower_80_usd"] <= fut_df["predicted_spend_usd"]).all()
    assert (fut_df["predicted_spend_usd"] <= fut_df["upper_80_usd"]).all()
    assert (fut_df["upper_80_usd"] <= fut_df["upper_95_usd"]).all()
    assert 0.0 <= summary["budget_breach_probability_pct"] <= 100.0


def test_full_model_evaluation_outputs(tmp_path):
    db_path = tmp_path / "finops.duckdb"
    eval_json = tmp_path / "eval.json"
    eval_md = tmp_path / "Model_Evaluation_Results.md"

    payload = run_full_model_evaluation(
        db_path=db_path,
        eval_json_path=eval_json,
        report_path=eval_md,
    )
    assert eval_json.exists()
    assert eval_md.exists()

    loaded = json.loads(eval_json.read_text(encoding="utf-8"))
    assert loaded["best_anomaly_model"] == payload["best_anomaly_model"]
    assert len(loaded["anomaly_benchmarks"]) == 3
    assert len(loaded["forecast_benchmarks"]) == 3

    md_text = eval_md.read_text(encoding="utf-8")
    assert "## 1. Anomaly Detection Benchmark" in md_text
    assert "## 2. 30-Day Spend Forecasting Benchmark" in md_text


def test_forecast_intervals_widen_with_horizon_and_accept_resid_std(tmp_path):
    cleaned, _ = run_stage1_pipeline(
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    daily_df = build_daily_spend_series(
        cleaned["fact_cloud_costs_focus"],
        cleaned["fact_product_telemetry"],
    )
    fut_df, summary = forecast_next_30_days(
        daily_df,
        model_name="holt_winters",
        horizon=30,
        resid_std=25.0,
    )
    width_day_1 = float(fut_df.iloc[0]["upper_95_usd"] - fut_df.iloc[0]["lower_95_usd"])
    width_day_30 = float(fut_df.iloc[-1]["upper_95_usd"] - fut_df.iloc[-1]["lower_95_usd"])
    assert width_day_30 > width_day_1
    assert summary["daily_residual_std_usd"] == 25.0

