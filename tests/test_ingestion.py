import io

import pandas as pd
import pytest

from src.ingestion.generate_raw_sources import generate_all_raw_sources
from src.ingestion.loaders import load_raw_sources, load_uploaded_cloud_csv


def test_generate_and_load_raw_sources(tmp_path):
    files = generate_all_raw_sources(output_dir=tmp_path, seed=42)
    assert len(files) == 8
    for path in files.values():
        assert path.exists()

    data = load_raw_sources(raw_dir=tmp_path)
    assert len(data["tenants"]) == 60
    assert len(data["features"]) == 4
    assert len(data["anomalies"]) == 8
    assert data["telemetry"]["usage_date"].nunique() == 180
    assert data["revenue"]["revenue_date"].nunique() == 180

    # Verify realistic data defects exist for the cleaning pipeline to catch
    assert "EUR" in set(data["gcp"]["currency"].unique())
    assert "INR" in set(data["azure"]["BillingCurrency"].unique())
    assert data["aws"].duplicated().sum() > 0
    assert data["azure"].duplicated().sum() > 0
    assert data["aws"]["resourceTags/user:env"].isin(["Prod", "PROD", "prd"]).any()


def test_deterministic_generation(tmp_path):
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    generate_all_raw_sources(output_dir=dir_a, seed=99)
    generate_all_raw_sources(output_dir=dir_b, seed=99)

    df_a = pd.read_csv(dir_a / "aws_cur_raw.csv")
    df_b = pd.read_csv(dir_b / "aws_cur_raw.csv")
    pd.testing.assert_frame_equal(df_a, df_b)


def test_custom_csv_upload_parser():
    sample = io.StringIO(
        "ChargePeriodStart,ProviderName,ServiceName,EffectiveCost,RegionName\n"
        "2026-10-01,AWS,Amazon EC2,125.50,us-east-1\n"
        "2026-10-02,GCP,BigQuery,48.20,us-central1\n"
    )
    parsed = load_uploaded_cloud_csv(sample)
    assert len(parsed) == 2
    assert list(parsed["provider_name"]) == ["AWS", "GCP"]
    assert parsed["effective_cost_usd"].sum() == pytest.approx(173.70)


def test_custom_csv_upload_missing_required():
    bad = io.StringIO("col_a,col_b\n1,2\n")
    with pytest.raises(ValueError, match="missing required fields"):
        load_uploaded_cloud_csv(bad)
