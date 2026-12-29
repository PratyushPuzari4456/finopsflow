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


def test_stable_resource_pricing_and_no_invalid_spot(tmp_path):
    generate_all_raw_sources(output_dir=tmp_path, seed=42)
    data = load_raw_sources(raw_dir=tmp_path)

    aws = data["aws"]
    assert (aws.groupby("lineItem/ResourceId")["pricing/term"].nunique() == 1).all()
    no_spot = aws[aws["product/ProductName"].isin(["Amazon RDS", "NAT Gateway"])]
    assert "Spot" not in set(no_spot["pricing/term"].unique())

    gcp = data["gcp"]
    assert (gcp.groupby("resource.name")["sku.pricing_tier"].nunique() == 1).all()

    azure = data["azure"]
    assert (azure.groupby("ResourceId")["PricingModel"].nunique() == 1).all()


def test_usage_weighted_tenant_costs_and_persistent_idle(tmp_path):
    import json

    generate_all_raw_sources(output_dir=tmp_path, seed=42)
    data = load_raw_sources(raw_dir=tmp_path)
    tenants = data["tenants"]
    fx = {"USD": 1.0, "EUR": 1.08, "INR": 0.012}

    aws_d = data["aws"].drop_duplicates()
    aws_d = aws_d[aws_d["resourceTags/user:tenant_id"].fillna("") != ""].assign(
        tenant_id=lambda d: d["resourceTags/user:tenant_id"],
        cost_usd=lambda d: d["lineItem/NetUnblendedCost"],
    )[["tenant_id", "cost_usd"]]

    gcp_d = data["gcp"].drop_duplicates()
    gcp_d = gcp_d[gcp_d["labels.tenant_id"].fillna("") != ""].assign(
        tenant_id=lambda d: d["labels.tenant_id"],
        cost_usd=lambda d: (d["cost"] + d["credits.amount"]) * d["currency"].map(fx),
    )[["tenant_id", "cost_usd"]]

    az_d = data["azure"].drop_duplicates().copy()
    az_d["tenant_id"] = az_d["Tags"].apply(lambda s: json.loads(s).get("tenant_id", ""))
    az_d = az_d[az_d["tenant_id"] != ""].assign(
        cost_usd=lambda d: d["EffectiveCostInBillingCurrency"] * d["BillingCurrency"].map(fx)
    )[["tenant_id", "cost_usd"]]

    direct = pd.concat([aws_d, gcp_d, az_d], ignore_index=True)
    by_tenant = direct.groupby("tenant_id")["cost_usd"].sum().reset_index()
    merged = tenants[["tenant_id", "plan_tier"]].merge(by_tenant, on="tenant_id", how="left").fillna({"cost_usd": 0.0})

    ent_mean = merged.loc[merged["plan_tier"] == "Enterprise", "cost_usd"].mean()
    free_mean = merged.loc[merged["plan_tier"] == "Free", "cost_usd"].mean()
    assert ent_mean > free_mean * 5

    assert data["aws"].loc[data["aws"]["lineItem/ResourceId"] == "i-aws-idle-001", "lineItem/UsageStartDate"].nunique() == 180
    assert data["azure"].loc[data["azure"]["ResourceId"] == "disk-az-orphan-01", "Date"].nunique() == 180


def test_custom_csv_upload_strips_whitespace_and_clips_negatives():
    sample = io.StringIO(
        "ChargePeriodStart,ProviderName,ServiceName,ServiceCategory,RegionName,BilledCost,EffectiveCost\n"
        "2026-10-01, AWS , Amazon EC2 , , ,10.00,25.00\n"
        "2026-10-02, , BigQuery , Analytics , us-central1 ,-5.00,-12.50\n"
    )
    parsed = load_uploaded_cloud_csv(sample)
    assert list(parsed["provider_name"]) == ["AWS", "Custom"]
    assert list(parsed["service_name"]) == ["Amazon EC2", "BigQuery"]
    assert list(parsed["service_category"]) == ["Other", "Analytics"]
    assert list(parsed["region"]) == ["global", "us-central1"]
    assert list(parsed["effective_cost_usd"]) == [25.0, 0.0]
    assert list(parsed["billed_cost_usd"]) == [25.0, 0.0]

    bad_dates = io.StringIO(
        "ChargePeriodStart,ServiceName,EffectiveCost\n"
        "not-a-date,Amazon EC2,10.00\n"
    )
    with pytest.raises(ValueError, match="no valid date rows"):
        load_uploaded_cloud_csv(bad_dates)


