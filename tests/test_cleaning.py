import json

import pytest

from src.ingestion.generate_raw_sources import generate_all_raw_sources
from src.ingestion.loaders import load_raw_sources
from src.pipeline.cleaner import clean_all_sources
from src.pipeline.validator import validate_cleaned_data


def test_clean_and_validate_end_to_end(tmp_path):
    raw_dir = tmp_path / "raw"
    audit_file = tmp_path / "audit.json"

    generate_all_raw_sources(output_dir=raw_dir, seed=42)
    raw = load_raw_sources(raw_dir)
    cleaned, stats = clean_all_sources(raw)
    audit = validate_cleaned_data(cleaned, stats, audit_path=audit_file)

    assert audit["all_checks_passed"] is True
    assert all(audit["checks"].values())
    assert audit_file.exists()

    saved = json.loads(audit_file.read_text(encoding="utf-8"))
    assert saved["all_checks_passed"] is True

    costs = cleaned["fact_cloud_costs_focus"]
    assert stats["total_duplicates_removed"] > 0
    assert stats["total_env_tags_standardized"] > 0
    assert stats["total_fx_converted_rows"] > 0
    assert set(costs["environment_tag"]).issubset({"production", "staging", "development", "untagged"})
    assert set(costs["provider_name"]) == {"AWS", "GCP", "Azure"}


def test_fx_conversion_and_gcp_credits(tmp_path):
    raw_dir = tmp_path / "raw"
    generate_all_raw_sources(output_dir=raw_dir, seed=7)
    raw = load_raw_sources(raw_dir)
    cleaned, _ = clean_all_sources(raw)

    costs = cleaned["fact_cloud_costs_focus"]
    gcp = costs[costs["provider_name"] == "GCP"]
    assert (gcp["effective_cost_usd"] < gcp["billed_cost_usd"]).all()

    azure_inr = costs[(costs["provider_name"] == "Azure") & (costs["original_currency"] == "INR")]
    assert len(azure_inr) > 0
    assert azure_inr["effective_cost_usd"].mean() < 500.0


def test_azure_json_tags_parsed(tmp_path):
    raw_dir = tmp_path / "raw"
    generate_all_raw_sources(output_dir=raw_dir, seed=11)
    raw = load_raw_sources(raw_dir)
    cleaned, _ = clean_all_sources(raw)

    azure = cleaned["fact_cloud_costs_focus"]
    azure = azure[azure["provider_name"] == "Azure"]
    assert (azure["team_tag"] != "unallocated").any()
    assert (azure["feature_id"] != "unallocated").any()
    assert (azure["tenant_id"] != "unallocated").any()
    assert azure["effective_cost_usd"].sum() == pytest.approx(
        azure["effective_cost_usd"].sum(), rel=1e-6
    )


def test_dynamic_env_standardization_counts_dev_and_whitespace(tmp_path):
    from src.pipeline.cleaner import _clean_aws

    raw_dir = tmp_path / "raw"
    generate_all_raw_sources(output_dir=raw_dir, seed=42)
    aws = load_raw_sources(raw_dir)["aws"].drop_duplicates().head(5).copy()
    aws["resourceTags/user:env"] = ["dev", " Prod ", "stage", "production", ""]

    cleaned_aws, stats = _clean_aws(aws)
    assert list(cleaned_aws["environment_tag"]) == [
        "development",
        "production",
        "staging",
        "production",
        "untagged",
    ]
    assert stats["aws_env_tags_standardized"] == 3


def test_service_merge_preserves_row_count_across_categories(tmp_path):
    raw_dir = tmp_path / "raw"
    generate_all_raw_sources(output_dir=raw_dir, seed=42)
    raw = load_raw_sources(raw_dir)

    dup_service = raw["aws"].iloc[[0]].copy()
    dup_service["product/servicecode"] = "AltCategory"
    dup_service["lineItem/ResourceId"] = "res-alt-01"
    import pandas as pd

    raw["aws"] = pd.concat([raw["aws"], dup_service], ignore_index=True)

    expected_rows = (
        len(raw["aws"].drop_duplicates())
        + len(raw["gcp"].drop_duplicates())
        + len(raw["azure"].drop_duplicates())
    )
    cleaned, _ = clean_all_sources(raw)
    assert len(cleaned["fact_cloud_costs_focus"]) == expected_rows

