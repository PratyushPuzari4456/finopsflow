CREATE OR REPLACE VIEW gold_daily_service_spend AS
WITH daily AS (
    SELECT
        usage_date,
        provider_name,
        service_category,
        service_name,
        ROUND(SUM(billed_cost_usd), 2) AS billed_cost_usd,
        ROUND(SUM(effective_cost_usd), 2) AS effective_cost_usd,
        ROUND(SUM(CASE WHEN is_tagged_properly THEN effective_cost_usd ELSE 0 END), 2) AS tagged_cost_usd,
        COUNT(*) AS line_items
    FROM v_silver_cloud_costs
    GROUP BY 1, 2, 3, 4
)
SELECT
    *,
    ROUND(
        AVG(effective_cost_usd) OVER (
            PARTITION BY provider_name, service_name
            ORDER BY usage_date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_7d_avg_usd,
    ROUND(
        effective_cost_usd - LAG(effective_cost_usd) OVER (
            PARTITION BY provider_name, service_name
            ORDER BY usage_date
        ),
        2
    ) AS dod_delta_usd
FROM daily;

CREATE OR REPLACE VIEW gold_monthly_finops_summary AS
SELECT
    STRFTIME(usage_date, '%Y-%m') AS billing_month,
    provider_name,
    ROUND(SUM(billed_cost_usd), 2) AS billed_cost_usd,
    ROUND(SUM(effective_cost_usd), 2) AS effective_cost_usd,
    ROUND(
        CASE
            WHEN SUM(billed_cost_usd) > 0
            THEN (SUM(billed_cost_usd) - SUM(effective_cost_usd)) / SUM(billed_cost_usd) * 100
            ELSE 0
        END,
        2
    ) AS effective_savings_rate_pct,
    ROUND(
        CASE
            WHEN SUM(effective_cost_usd) > 0
            THEN SUM(CASE WHEN pricing_category = 'Committed' THEN effective_cost_usd ELSE 0 END)
                 / SUM(effective_cost_usd) * 100
            ELSE 0
        END,
        2
    ) AS commitment_coverage_pct,
    ROUND(
        CASE
            WHEN SUM(effective_cost_usd) > 0
            THEN SUM(CASE WHEN is_tagged_properly THEN effective_cost_usd ELSE 0 END)
                 / SUM(effective_cost_usd) * 100
            ELSE 0
        END,
        2
    ) AS tag_coverage_pct
FROM v_silver_cloud_costs
GROUP BY 1, 2
ORDER BY 1, 2;

CREATE OR REPLACE VIEW gold_tag_hygiene_by_team AS
SELECT
    provider_name,
    team_tag,
    environment_tag,
    COUNT(*) AS record_count,
    ROUND(SUM(effective_cost_usd), 2) AS effective_cost_usd,
    ROUND(SUM(CASE WHEN NOT is_tagged_properly THEN effective_cost_usd ELSE 0 END), 2) AS untagged_cost_usd
FROM v_silver_cloud_costs
GROUP BY 1, 2, 3
ORDER BY untagged_cost_usd DESC, effective_cost_usd DESC;
