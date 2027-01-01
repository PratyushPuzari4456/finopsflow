from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from src.config import DB_PATH, DEFAULT_MONTHLY_BUDGET_USD, DELIVERABLES_DIR, EVAL_JSON_PATH
from src.models.anomaly_detector import attribute_anomaly_root_cause, run_anomaly_detection
from src.models.forecaster import build_daily_spend_series, forecast_next_30_days, run_forecast_backtest
from src.pipeline.warehouse import build_warehouse


def evaluate_anomaly_models(anomaly_df: pd.DataFrame, ground_truth_df: pd.DataFrame) -> list[dict[str, Any]]:
    gt_keys = set(
        zip(
            ground_truth_df["usage_date"].astype(str),
            ground_truth_df["provider_name"].astype(str),
            ground_truth_df["service_name"].astype(str),
        )
    )
    y_true = np.array(
        [
            1 if (r.usage_date, r.provider_name, r.service_name) in gt_keys else 0
            for r in anomaly_df.itertuples(index=False)
        ],
        dtype=int,
    )

    models = [
        ("modified_zscore", "modified_zscore_flag", "modified_zscore_score"),
        ("stl_residual", "stl_residual_flag", "stl_residual_score"),
        ("isolation_forest", "isolation_forest_flag", "isolation_forest_score"),
    ]
    results = []
    for name, flag_col, score_col in models:
        y_pred = anomaly_df[flag_col].astype(int).to_numpy()
        y_score = anomaly_df[score_col].to_numpy(dtype=float)

        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0

        results.append(
            {
                "model": name,
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "roc_auc": round(auc, 4),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
            }
        )
    return sorted(results, key=lambda x: (x["f1_score"], x["roc_auc"]), reverse=True)


def evaluate_forecast_models(backtest_df: pd.DataFrame) -> list[dict[str, Any]]:
    y_true = backtest_df["actual_usd"].to_numpy(dtype=float)
    models = [
        ("seasonal_naive", "seasonal_naive_usd"),
        ("holt_winters", "holt_winters_usd"),
        ("hist_gbr", "hist_gbr_usd"),
    ]
    results = []
    for name, col in models:
        y_pred = backtest_df[col].to_numpy(dtype=float)
        nonzero = np.where(y_true > 0, y_true, 1.0)
        mape = float(np.mean(np.abs((y_true - y_pred) / nonzero)) * 100.0)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))
        results.append(
            {
                "model": name,
                "mape_pct": round(mape, 2),
                "rmse_usd": round(rmse, 2),
                "mae_usd": round(mae, 2),
                "r2_score": round(r2, 4),
            }
        )
    return sorted(results, key=lambda x: (x["mape_pct"], x["rmse_usd"]))


def _render_markdown_report(payload: dict[str, Any]) -> str:
    anom_rows = "\n".join(
        f"| {r['model']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1_score']:.4f} | "
        f"{r['roc_auc']:.4f} | {r['true_positives']} | {r['false_positives']} | {r['false_negatives']} |"
        for r in payload["anomaly_benchmarks"]
    )
    fcst_rows = "\n".join(
        f"| {r['model']} | {r['mape_pct']:.2f}% | ${r['rmse_usd']:,.2f} | ${r['mae_usd']:,.2f} | {r['r2_score']:.4f} |"
        for r in payload["forecast_benchmarks"]
    )
    fcst_summary = payload["next_30d_forecast_summary"]
    return f"""# Model Evaluation Results

Benchmarks produced from the cleaned 180-day multi-cloud dataset (`AWS`, `GCP`, `Azure`).

## 1. Anomaly Detection Benchmark
Evaluated at `(usage_date, provider_name, service_name)` granularity against {payload['ground_truth_anomaly_count']} labeled cost spike events. All rolling baseline features are shifted by one day (`shift(1)`) so anomalies do not inflate their own baselines.

| Model | Precision | Recall | F1 | ROC-AUC | TP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{anom_rows}

- **Selected model:** `{payload['best_anomaly_model']}` (highest F1, tie-broken by ROC-AUC).
- **Root-cause alerts generated:** {payload['detected_root_cause_count']} service-day incidents mapped to top resource, feature, and tenant.

## 2. 30-Day Spend Forecasting Benchmark
Time-ordered split: first 150 days for training, final 30 days as an out-of-time holdout test set.

| Model | MAPE | RMSE (USD) | MAE (USD) | R2 |
| :--- | :---: | :---: | :---: | :---: |
{fcst_rows}

- **Selected model:** `{payload['best_forecast_model']}` (lowest MAPE, tie-broken by RMSE).

## 3. Next 30-Day Budget Projection ({fcst_summary['model_used']})
- Projected 30-day spend: **${fcst_summary['projected_30d_total_usd']:,.2f}**
- Monthly budget: **${fcst_summary['monthly_budget_usd']:,.2f}**
- Variance to budget: **${fcst_summary['variance_to_budget_usd']:+,.2f}**
- Budget breach probability: **{fcst_summary['budget_breach_probability_pct']:.1f}%**
"""


def run_full_model_evaluation(
    db_path: Path = DB_PATH,
    eval_json_path: Path = EVAL_JSON_PATH,
    report_path: Path = DELIVERABLES_DIR / "Model_Evaluation_Results.md",
    monthly_budget_usd: float = DEFAULT_MONTHLY_BUDGET_USD,
) -> dict[str, Any]:
    tables, _ = build_warehouse(db_path=db_path)
    costs = tables["fact_cloud_costs_focus"]
    telemetry = tables["fact_product_telemetry"]
    ground_truth = tables["anomaly_ground_truth"]

    anomaly_df = run_anomaly_detection(costs, telemetry)
    anomaly_benchmarks = evaluate_anomaly_models(anomaly_df, ground_truth)
    best_anom = anomaly_benchmarks[0]["model"]
    best_anom_flag = f"{best_anom}_flag"
    root_causes = attribute_anomaly_root_cause(costs, anomaly_df, flag_col=best_anom_flag)

    daily_df = build_daily_spend_series(costs, telemetry)
    backtest_df, resid_stds = run_forecast_backtest(daily_df, horizon=30)
    forecast_benchmarks = evaluate_forecast_models(backtest_df)
    best_fcst = forecast_benchmarks[0]["model"]
    _, next_30d_summary = forecast_next_30_days(
        daily_df,
        model_name=best_fcst,
        horizon=30,
        monthly_budget_usd=monthly_budget_usd,
        resid_std=resid_stds[best_fcst],
    )

    payload = {
        "ground_truth_anomaly_count": int(len(ground_truth)),
        "best_anomaly_model": best_anom,
        "detected_root_cause_count": int(len(root_causes)),
        "anomaly_benchmarks": anomaly_benchmarks,
        "best_forecast_model": best_fcst,
        "forecast_benchmarks": forecast_benchmarks,
        "next_30d_forecast_summary": next_30d_summary,
    }

    eval_json_path.parent.mkdir(parents=True, exist_ok=True)
    eval_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_markdown_report(payload), encoding="utf-8")
    return payload


if __name__ == "__main__":
    summary = run_full_model_evaluation()
    print(json.dumps(summary, indent=2))
