from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_DIR, RANDOM_SEED, SIMULATION_DAYS, START_DATE

FEATURES = [
    ("feat_core_api", "Core API", "platform", "api_requests"),
    ("feat_analytics", "Analytics Query Engine", "data", "compute_seconds"),
    ("feat_ai_copilot", "AI Copilot", "ml", "ai_tokens_thousands"),
    ("feat_ingest", "Realtime Ingest", "infra", "storage_gb_day"),
]

PLAN_CONFIG = {
    "Free": {"count": 15, "mrr_range": (0.0, 0.0), "usage_scale": 0.18},
    "Starter": {"count": 20, "mrr_range": (199.0, 499.0), "usage_scale": 0.65},
    "Growth": {"count": 17, "mrr_range": (1200.0, 3200.0), "usage_scale": 1.60},
    "Enterprise": {"count": 8, "mrr_range": (6500.0, 14000.0), "usage_scale": 3.80},
}

INDUSTRIES = ["FinTech", "E-Commerce", "HealthTech", "Logistics", "SaaS", "EdTech"]
REGIONS = ["us-east-1", "eu-west-1", "ap-south-1"]
DIRTY_ENVS = ["production", "Prod", "PROD", "prd", "staging", "Staging", "dev", ""]

ANOMALY_EVENTS = [
    ("2026-07-24", "AWS", "Amazon EC2", 2.85, "runaway_gpu_job", "feat_ai_copilot", "ten_018", "Runaway GPU inference loop on p4d nodes"),
    ("2026-08-11", "GCP", "BigQuery", 3.40, "unpartitioned_scan", "feat_analytics", "ten_029", "Unpartitioned full-table BI scan"),
    ("2026-08-29", "AWS", "NAT Gateway", 3.10, "cross_az_egress", "feat_ingest", "ten_041", "Misconfigured cross-region replication traffic"),
    ("2026-09-16", "Azure", "Azure OpenAI", 2.95, "prompt_retry_storm", "feat_ai_copilot", "ten_022", "Client retry storm on token endpoint"),
    ("2026-10-05", "GCP", "Cloud Storage", 2.60, "snapshot_leak", "feat_ingest", "ten_035", "Unexpired temporary export buckets"),
    ("2026-10-27", "AWS", "Amazon RDS", 2.45, "iops_burst", "feat_core_api", "ten_048", "Provisioned IOPS spike during migration"),
    ("2026-11-18", "Azure", "Virtual Machines", 2.75, "orphan_autoscale", "feat_analytics", "ten_031", "Autoscaler stuck at max replica count"),
    ("2026-12-10", "AWS", "Amazon EC2", 3.20, "leaked_batch_cluster", "feat_ai_copilot", "ten_019", "Orphaned batch training instances left running"),
]


def _build_tenants(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    idx = 1
    whale_ids = {"ten_018", "ten_019", "ten_022", "ten_029", "ten_035"}
    for tier, cfg in PLAN_CONFIG.items():
        for _ in range(cfg["count"]):
            tenant_id = f"ten_{idx:03d}"
            low, high = cfg["mrr_range"]
            mrr = 0.0 if high == 0 else round(float(rng.uniform(low, high)), 2)
            signup_offset = int(rng.integers(30, 365))
            signup_date = (pd.Timestamp(START_DATE) - pd.Timedelta(days=signup_offset)).strftime("%Y-%m-%d")
            rows.append(
                {
                    "tenant_id": tenant_id,
                    "tenant_name": f"Org_{idx:03d}_{tier[:3].upper()}",
                    "plan_tier": tier,
                    "industry": str(rng.choice(INDUSTRIES)),
                    "region": str(rng.choice(REGIONS, p=[0.5, 0.25, 0.25])),
                    "contracted_mrr_usd": mrr,
                    "signup_date": signup_date,
                    "is_heavy_usage_profile": tenant_id in whale_ids,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def _build_telemetry_and_revenue(
    tenants: pd.DataFrame, dates: pd.DatetimeIndex, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tel_rows = []
    rev_rows = []

    for day_idx, dt in enumerate(dates):
        dt_str = dt.strftime("%Y-%m-%d")
        weekday_mult = 0.72 if dt.weekday() >= 5 else 1.05
        growth_mult = 1.0 + 0.18 * (day_idx / max(len(dates) - 1, 1))

        for row in tenants.itertuples(index=False):
            tier_scale = PLAN_CONFIG[row.plan_tier]["usage_scale"]
            whale_mult = 4.5 if row.is_heavy_usage_profile else 1.0

            daily_rev = round(row.contracted_mrr_usd / 30.0, 2)
            rev_rows.append(
                {
                    "revenue_date": dt_str,
                    "tenant_id": row.tenant_id,
                    "plan_tier": row.plan_tier,
                    "recognized_revenue_usd": daily_rev,
                }
            )

            for feat_id, _, _, _ in FEATURES:
                feat_mult = 1.8 if (feat_id == "feat_ai_copilot" and row.is_heavy_usage_profile) else 1.0
                noise = float(rng.uniform(0.85, 1.15))
                scale = tier_scale * whale_mult * feat_mult * weekday_mult * growth_mult * noise

                dau = max(1, int(round(18 * scale)))
                api_req = max(50, int(round(4200 * scale)))
                compute_sec = round(float(680 * scale), 2)
                storage_gb = round(float(35 * tier_scale * growth_mult * rng.uniform(0.95, 1.05)), 2)
                ai_tokens_k = max(0, int(round(120 * scale))) if feat_id == "feat_ai_copilot" else int(round(12 * scale))

                tel_rows.append(
                    {
                        "usage_date": dt_str,
                        "tenant_id": row.tenant_id,
                        "feature_id": feat_id,
                        "active_users_dau": dau,
                        "api_requests": api_req,
                        "compute_seconds": compute_sec,
                        "storage_gb_day": storage_gb,
                        "ai_tokens_thousands": ai_tokens_k,
                    }
                )

    return pd.DataFrame(tel_rows), pd.DataFrame(rev_rows)


def _build_cloud_exports(
    tenants: pd.DataFrame, dates: pd.DatetimeIndex, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    anomaly_map = {(a[0], a[1], a[2]): a for a in ANOMALY_EVENTS}
    whale_ids = tenants.loc[tenants["is_heavy_usage_profile"], "tenant_id"].tolist()
    non_whale_df = tenants.loc[~tenants["is_heavy_usage_profile"]]
    non_whale_ids = non_whale_df["tenant_id"].tolist()
    raw_weights = np.array([PLAN_CONFIG[t]["usage_scale"] for t in non_whale_df["plan_tier"]], dtype=float)
    non_whale_probs = raw_weights / raw_weights.sum()

    aws_services = [
        ("Amazon EC2", "Compute", "feat_ai_copilot", "ml", 195.0, "Hours", False, ("OnDemand", "Reserved", "OnDemand")),
        ("Amazon RDS", "Database", "feat_core_api", "platform", 110.0, "Hours", True, ("Reserved", "OnDemand", "OnDemand")),
        ("Amazon S3", "Storage", "feat_ingest", "infra", 55.0, "GB-Mo", False, ("OnDemand", "OnDemand", "OnDemand")),
        ("NAT Gateway", "Networking", "feat_ingest", "infra", 48.0, "GB", True, ("OnDemand", "OnDemand", "OnDemand")),
        ("Amazon EKS", "Compute", "feat_core_api", "platform", 125.0, "Hours", True, ("Reserved", "OnDemand", "Spot")),
    ]
    gcp_services = [
        ("BigQuery", "Analytics", "feat_analytics", "data", 135.0, "TB-Scanned", False, ("OnDemand", "Committed")),
        ("Compute Engine", "Compute", "feat_analytics", "data", 105.0, "Hours", False, ("Committed", "OnDemand")),
        ("Cloud Storage", "Storage", "feat_ingest", "infra", 42.0, "GB-Mo", False, ("OnDemand", "OnDemand")),
    ]
    azure_services = [
        ("Azure OpenAI", "AI/ML", "feat_ai_copilot", "ml", 165.0, "1K-Tokens", False, ("OnDemand", "Reserved")),
        ("Virtual Machines", "Compute", "feat_analytics", "data", 95.0, "Hours", False, ("Reserved", "OnDemand")),
        ("Managed Disks", "Storage", "feat_core_api", "platform", 38.0, "GB-Mo", False, ("OnDemand", "OnDemand")),
    ]

    aws_rows, gcp_rows, azure_rows = [], [], []
    orphan_disks = {"disk-az-orphan-01"}

    for day_idx, dt in enumerate(dates):
        dt_str = dt.strftime("%Y-%m-%d")
        weekday_mult = 0.78 if dt.weekday() >= 5 else 1.06
        growth_mult = 1.0 + 0.16 * (day_idx / max(len(dates) - 1, 1))

        # AWS CUR rows
        for svc, cat, feat, team, base_cost, unit, is_shared, slot_pricing in aws_services:
            anom = anomaly_map.get((dt_str, "AWS", svc))
            for slot in range(3):
                pricing = slot_pricing[slot]
                if svc == "Amazon EC2" and slot == 2:
                    res_id = "i-aws-idle-001"
                    cpu_pct = round(float(rng.uniform(4.0, 12.5)), 1)
                else:
                    res_id = f"res-aws-{svc.split()[-1].lower()}-{slot + 1:02d}"
                    cpu_pct = round(float(rng.uniform(35.0, 82.0)), 1) if cat == "Compute" else np.nan

                cost = base_cost * weekday_mult * growth_mult * float(rng.uniform(0.88, 1.12)) / 3.0
                if anom and slot == 0:
                    cost += base_cost * growth_mult * (anom[3] - 1.0) * 0.70

                discount = 0.72 if pricing == "Reserved" else (0.55 if pricing == "Spot" else 1.0)
                eff_cost = round(cost * discount, 4)
                billed_cost = round(cost, 4)
                qty = round(billed_cost / max(float(rng.uniform(0.8, 1.6)), 0.1), 2)

                untagged = (not is_shared) and (rng.random() < 0.11)
                if anom and slot == 0:
                    t_id = anom[6]
                    f_tag = anom[5]
                elif is_shared or untagged:
                    t_id = ""
                    f_tag = "" if untagged else feat
                else:
                    use_whale = feat == "feat_ai_copilot" and rng.random() < 0.45
                    t_id = str(rng.choice(whale_ids) if use_whale else rng.choice(non_whale_ids, p=non_whale_probs))
                    f_tag = feat

                env_tag = "" if untagged else str(rng.choice(DIRTY_ENVS[:7], p=[0.35, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05]))
                aws_rows.append(
                    {
                        "lineItem/UsageStartDate": dt_str,
                        "lineItem/ResourceId": res_id,
                        "product/ProductName": svc,
                        "product/servicecode": cat,
                        "product/region": str(rng.choice(["us-east-1", "eu-west-1"])),
                        "pricing/term": pricing,
                        "lineItem/LineItemType": "Usage",
                        "lineItem/UsageAmount": qty,
                        "pricing/unit": unit,
                        "lineItem/UnblendedCost": billed_cost,
                        "lineItem/NetUnblendedCost": eff_cost,
                        "lineItem/CurrencyCode": "USD",
                        "resourceTags/user:env": env_tag,
                        "resourceTags/user:team": "" if untagged else team,
                        "resourceTags/user:feature": f_tag,
                        "resourceTags/user:tenant_id": t_id,
                        "metrics/cpu_util_pct": cpu_pct,
                    }
                )

        # GCP Billing rows (mix of USD and EUR + credits)
        for svc, cat, feat, team, base_cost, unit, _, slot_pricing in gcp_services:
            anom = anomaly_map.get((dt_str, "GCP", svc))
            for slot in range(2):
                res_id = f"gcp-{svc.lower().replace(' ', '-')}-{slot + 1:02d}"
                region = "europe-west1" if slot == 1 else "us-central1"
                currency = "EUR" if region == "europe-west1" else "USD"
                fx_div = 1.08 if currency == "EUR" else 1.0
                pricing = slot_pricing[slot]

                cost_usd = base_cost * weekday_mult * growth_mult * float(rng.uniform(0.86, 1.14)) / 2.0
                if anom and slot == 0:
                    cost_usd += base_cost * growth_mult * (anom[3] - 1.0) * 0.70

                raw_cost = round(cost_usd / fx_div, 4)
                credit = round(-raw_cost * (0.22 if pricing == "Committed" else 0.03), 4)
                untagged = rng.random() < 0.12
                if anom and slot == 0:
                    t_id, f_tag = anom[6], anom[5]
                elif untagged:
                    t_id, f_tag = "", ""
                else:
                    use_whale = feat == "feat_analytics" and rng.random() < 0.25
                    t_id = str(rng.choice(whale_ids) if use_whale else rng.choice(non_whale_ids, p=non_whale_probs))
                    f_tag = feat

                cpu_pct = round(float(rng.uniform(8.0, 14.0)), 1) if (svc == "Compute Engine" and slot == 1) else (
                    round(float(rng.uniform(40.0, 78.0)), 1) if cat == "Compute" else np.nan
                )
                gcp_rows.append(
                    {
                        "usage_start_time": f"{dt_str}T00:00:00Z",
                        "resource.name": res_id,
                        "service.description": svc,
                        "service.category": cat,
                        "location.region": region,
                        "sku.pricing_tier": pricing,
                        "cost_type": "Usage",
                        "usage.amount": round(cost_usd * 1.4, 2),
                        "usage.unit": unit,
                        "cost": raw_cost,
                        "credits.amount": credit,
                        "currency": currency,
                        "labels.env": "" if untagged else str(rng.choice(DIRTY_ENVS[:6])),
                        "labels.team": "" if untagged else team,
                        "labels.feature": f_tag,
                        "labels.tenant_id": t_id,
                        "metrics.cpu_util_pct": cpu_pct,
                    }
                )

        # Azure Cost rows (mix of USD and INR + JSON tags + orphan disks)
        for svc, cat, feat, team, base_cost, unit, _, slot_pricing in azure_services:
            anom = anomaly_map.get((dt_str, "Azure", svc))
            for slot in range(2):
                pricing = slot_pricing[slot]
                if svc == "Managed Disks" and slot == 1:
                    res_id = "disk-az-orphan-01"
                    cpu_pct = 0.0
                else:
                    res_id = f"az-{svc.lower().replace(' ', '-')}-{slot + 1:02d}"
                    cpu_pct = round(float(rng.uniform(38.0, 80.0)), 1) if cat == "Compute" else np.nan

                region = "centralindia" if slot == 1 else "eastus"
                currency = "INR" if region == "centralindia" else "USD"
                fx_div = 0.012 if currency == "INR" else 1.0

                cost_usd = base_cost * weekday_mult * growth_mult * float(rng.uniform(0.87, 1.13)) / 2.0
                if anom and slot == 0:
                    cost_usd += base_cost * growth_mult * (anom[3] - 1.0) * 0.70

                billed_local = round(cost_usd / fx_div, 4)
                eff_local = round(billed_local * (0.75 if pricing == "Reserved" else 1.0), 4)

                untagged = (res_id in orphan_disks) or (rng.random() < 0.10)
                if anom and slot == 0:
                    t_id, f_tag = anom[6], anom[5]
                elif untagged:
                    t_id, f_tag = "", ""
                else:
                    use_whale = feat == "feat_ai_copilot" and rng.random() < 0.45
                    t_id = str(rng.choice(whale_ids) if use_whale else rng.choice(non_whale_ids, p=non_whale_probs))
                    f_tag = feat

                tags_dict = {} if untagged else {
                    "env": str(rng.choice(DIRTY_ENVS[:7])),
                    "team": team,
                    "feature": f_tag,
                    "tenant_id": t_id,
                }
                azure_rows.append(
                    {
                        "Date": dt_str,
                        "ResourceId": res_id,
                        "MeterCategory": cat,
                        "ServiceName": svc,
                        "ResourceLocation": region,
                        "PricingModel": pricing,
                        "ChargeType": "Usage",
                        "Quantity": round(cost_usd * 1.1, 2),
                        "UnitOfMeasure": unit,
                        "CostInBillingCurrency": billed_local,
                        "EffectiveCostInBillingCurrency": eff_local,
                        "BillingCurrency": currency,
                        "Tags": json.dumps(tags_dict),
                        "CpuUtilPct": cpu_pct,
                    }
                )

    aws_df = pd.DataFrame(aws_rows)
    gcp_df = pd.DataFrame(gcp_rows)
    azure_df = pd.DataFrame(azure_rows)

    # Inject realistic duplicate export rows (~1.5%) in AWS and Azure
    aws_dups = aws_df.sample(frac=0.015, random_state=RANDOM_SEED)
    azure_dups = azure_df.sample(frac=0.018, random_state=RANDOM_SEED + 1)
    aws_df = pd.concat([aws_df, aws_dups], ignore_index=True)
    azure_df = pd.concat([azure_df, azure_dups], ignore_index=True)

    anomaly_df = pd.DataFrame(
        ANOMALY_EVENTS,
        columns=[
            "usage_date",
            "provider_name",
            "service_name",
            "injected_multiplier",
            "anomaly_type",
            "root_cause_feature",
            "root_cause_tenant_id",
            "description",
        ],
    )
    return aws_df, gcp_df, azure_df, anomaly_df


def generate_all_raw_sources(output_dir: Path = RAW_DIR, seed: int = RANDOM_SEED) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=START_DATE, periods=SIMULATION_DAYS, freq="D")

    tenants_df = _build_tenants(rng)
    telemetry_df, revenue_df = _build_telemetry_and_revenue(tenants_df, dates, rng)
    aws_df, gcp_df, azure_df, anomaly_df = _build_cloud_exports(tenants_df, dates, rng)

    features_df = pd.DataFrame(
        FEATURES,
        columns=["feature_id", "feature_name", "owning_team", "primary_driver_metric"],
    )

    files = {
        "tenants": output_dir / "dim_tenants_raw.csv",
        "features": output_dir / "dim_features_raw.csv",
        "telemetry": output_dir / "product_telemetry_raw.csv",
        "revenue": output_dir / "revenue_daily_raw.csv",
        "aws": output_dir / "aws_cur_raw.csv",
        "gcp": output_dir / "gcp_billing_raw.csv",
        "azure": output_dir / "azure_cost_raw.csv",
        "anomalies": output_dir / "anomaly_ground_truth.csv",
    }

    tenants_df.drop(columns=["is_heavy_usage_profile"]).to_csv(files["tenants"], index=False)
    features_df.to_csv(files["features"], index=False)
    telemetry_df.to_csv(files["telemetry"], index=False)
    revenue_df.to_csv(files["revenue"], index=False)
    aws_df.to_csv(files["aws"], index=False)
    gcp_df.to_csv(files["gcp"], index=False)
    azure_df.to_csv(files["azure"], index=False)
    anomaly_df.to_csv(files["anomalies"], index=False)

    return files


if __name__ == "__main__":
    written = generate_all_raw_sources()
    for name, path in written.items():
        print(f"{name}: {path}")
