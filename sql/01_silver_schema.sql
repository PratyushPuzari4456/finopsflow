CREATE OR REPLACE VIEW v_silver_cloud_costs AS
SELECT
    record_id,
    CAST(usage_date AS DATE) AS usage_date,
    provider_name,
    service_id,
    service_category,
    service_name,
    resource_id,
    region,
    pricing_category,
    charge_type,
    original_currency,
    consumed_quantity,
    consumed_unit,
    cpu_util_pct,
    environment_tag,
    team_tag,
    feature_id,
    tenant_id,
    is_tagged_properly,
    billed_cost_usd,
    effective_cost_usd
FROM fact_cloud_costs_focus;

CREATE OR REPLACE VIEW v_silver_telemetry AS
SELECT
    CAST(usage_date AS DATE) AS usage_date,
    tenant_id,
    feature_id,
    active_users_dau,
    api_requests,
    compute_seconds,
    storage_gb_day,
    ai_tokens_thousands
FROM fact_product_telemetry;

CREATE OR REPLACE VIEW v_silver_revenue AS
SELECT
    CAST(revenue_date AS DATE) AS revenue_date,
    tenant_id,
    plan_tier,
    recognized_revenue_usd
FROM fact_revenue_daily;
