import numpy as np

from src.models.anomaly_detector import attribute_anomaly_root_cause, run_anomaly_detection
from src.models.evaluator import evaluate_anomaly_models
from src.pipeline.validator import run_stage1_pipeline


def test_anomaly_detection_and_root_cause(tmp_path):
    cleaned, _ = run_stage1_pipeline(
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    costs = cleaned["fact_cloud_costs_focus"]
    telemetry = cleaned["fact_product_telemetry"]
    ground_truth = cleaned["anomaly_ground_truth"]

    results = run_anomaly_detection(costs, telemetry)
    for col in ["modified_zscore_flag", "stl_residual_flag", "isolation_forest_flag"]:
        assert col in results.columns
        assert results[col].dtype == bool

    for col in ["modified_zscore_score", "stl_residual_score", "isolation_forest_score"]:
        assert np.isfinite(results[col]).all()

    # Check that shifted rolling median does not leak an anomaly into its own baseline
    sample_gt = ground_truth.iloc[0]
    row = results[
        (results["usage_date"] == sample_gt["usage_date"])
        & (results["provider_name"] == sample_gt["provider_name"])
        & (results["service_name"] == sample_gt["service_name"])
    ].iloc[0]
    assert row["rolling_7d_median"] < row["daily_spend_usd"] * 0.8

    benchmarks = evaluate_anomaly_models(results, ground_truth)
    best = benchmarks[0]
    assert best["recall"] >= 0.75, f"Best anomaly model recall too low: {benchmarks}"
    assert best["f1_score"] >= 0.65, f"Best anomaly model F1 too low: {benchmarks}"
    assert best["roc_auc"] >= 0.90, f"Best anomaly model ROC-AUC too low: {benchmarks}"

    best_flag = f"{best['model']}_flag"
    rc = attribute_anomaly_root_cause(costs, results, flag_col=best_flag)
    assert not rc.empty
    matched = rc.merge(
        ground_truth,
        left_on=["usage_date", "provider_name", "service_name"],
        right_on=["usage_date", "provider_name", "service_name"],
        how="inner",
    )
    assert len(matched) >= 6
    assert (matched["top_feature_id"] == matched["root_cause_feature"]).mean() >= 0.75
    assert (matched["top_tenant_id"] == matched["root_cause_tenant_id"]).mean() >= 0.75


def test_isolation_forest_non_negative_zero_below_median(tmp_path):
    cleaned, _ = run_stage1_pipeline(
        raw_dir=tmp_path / "raw",
        audit_path=tmp_path / "audit.json",
    )
    results = run_anomaly_detection(
        cleaned["fact_cloud_costs_focus"],
        cleaned["fact_product_telemetry"],
    )
    assert (results["isolation_forest_score"] >= 0.0).all()
    below_median = results[results["spend_to_median_ratio"] <= 1.0]
    assert not below_median.empty
    assert (below_median["isolation_forest_score"] == 0.0).all()

