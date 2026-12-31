-- Reusable KPI views for portfolio health and collections funnel monitoring.
-- Denominators are explicitly defined to avoid ambiguous percentages:
--   contactability_rate = contacted / delinquent_accounts
--   rpc_rate            = rpc / contacted  (conditional on reaching a line)
--   ptp_rate            = ptp / rpc        (conditional on right-party contact)
--   kept_ptp_rate       = kept_ptp / ptp   (conditional on promise made)
--   cure_rate           = cured / delinquent_accounts
--   recovery_rate       = SUM(amount_paid_inr) / SUM(overdue_amount_inr)

DROP VIEW IF EXISTS v_portfolio_monthly_kpis;
DROP VIEW IF EXISTS v_bucket_funnel_kpis;
DROP VIEW IF EXISTS v_channel_kpis;
DROP VIEW IF EXISTS v_experiment_account_level;

CREATE VIEW v_portfolio_monthly_kpis AS
WITH base AS (
    SELECT
        lc.cycle_id,
        lc.cycle_month,
        lc.start_dpd_bucket,
        lc.overdue_amount_inr,
        lc.amount_paid_inr,
        lc.cured_in_cycle,
        lc.bounced_in_cycle,
        COALESCE(co.contacted, 0) AS contacted,
        COALESCE(co.rpc, 0) AS rpc,
        COALESCE(co.ptp, 0) AS ptp,
        COALESCE(co.kept_ptp, 0) AS kept_ptp,
        COALESCE(co.cost_inr, 0.0) AS cost_inr
    FROM loan_cycles lc
    LEFT JOIN collection_outcomes co
        ON co.loan_id = lc.loan_id AND co.cycle_id = lc.cycle_id
)
SELECT
    cycle_id,
    cycle_month,
    COUNT(*) AS total_loans,
    SUM(CASE WHEN start_dpd_bucket = '0 (Current)' THEN 1 ELSE 0 END) AS current_start_loans,
    SUM(CASE WHEN start_dpd_bucket != '0 (Current)' THEN 1 ELSE 0 END) AS delinquent_start_loans,
    SUM(CASE WHEN start_dpd_bucket = '90+ (NPA)' THEN 1 ELSE 0 END) AS npa_start_loans,
    ROUND(
        1.0 * SUM(bounced_in_cycle)
        / NULLIF(SUM(CASE WHEN start_dpd_bucket = '0 (Current)' THEN 1 ELSE 0 END), 0),
        6
    ) AS bounce_rate,
    ROUND(
        1.0 * SUM(CASE WHEN start_dpd_bucket != '0 (Current)' THEN cured_in_cycle ELSE 0 END)
        / NULLIF(SUM(CASE WHEN start_dpd_bucket != '0 (Current)' THEN 1 ELSE 0 END), 0),
        6
    ) AS cure_rate,
    ROUND(
        SUM(CASE WHEN start_dpd_bucket != '0 (Current)' THEN amount_paid_inr ELSE 0 END)
        / NULLIF(SUM(CASE WHEN start_dpd_bucket != '0 (Current)' THEN overdue_amount_inr ELSE 0 END), 0),
        6
    ) AS recovery_rate,
    ROUND(
        1.0 * SUM(CASE WHEN start_dpd_bucket != '0 (Current)' THEN contacted ELSE 0 END)
        / NULLIF(SUM(CASE WHEN start_dpd_bucket != '0 (Current)' THEN 1 ELSE 0 END), 0),
        6
    ) AS contactability_rate,
    ROUND(SUM(cost_inr), 2) AS total_collection_cost_inr,
    ROUND(
        SUM(cost_inr)
        / NULLIF(SUM(CASE WHEN start_dpd_bucket != '0 (Current)' THEN cured_in_cycle ELSE 0 END), 0),
        2
    ) AS cost_per_cure_inr
FROM base
GROUP BY cycle_id, cycle_month
ORDER BY cycle_id;

CREATE VIEW v_bucket_funnel_kpis AS
SELECT
    lc.start_dpd_bucket,
    COUNT(*) AS accounts,
    SUM(co.contacted) AS contacted_cnt,
    SUM(co.rpc) AS rpc_cnt,
    SUM(co.ptp) AS ptp_cnt,
    SUM(co.kept_ptp) AS kept_ptp_cnt,
    SUM(lc.cured_in_cycle) AS cured_cnt,
    ROUND(1.0 * SUM(co.contacted) / COUNT(*), 6) AS contactability_rate,
    ROUND(1.0 * SUM(co.rpc) / NULLIF(SUM(co.contacted), 0), 6) AS rpc_given_contact,
    ROUND(1.0 * SUM(co.ptp) / NULLIF(SUM(co.rpc), 0), 6) AS ptp_given_rpc,
    ROUND(1.0 * SUM(co.kept_ptp) / NULLIF(SUM(co.ptp), 0), 6) AS kept_ptp_rate,
    ROUND(1.0 * SUM(lc.cured_in_cycle) / COUNT(*), 6) AS cure_rate,
    ROUND(SUM(lc.amount_paid_inr) / NULLIF(SUM(lc.overdue_amount_inr), 0), 6) AS recovery_rate,
    ROUND(SUM(co.cost_inr) / COUNT(*), 2) AS avg_cost_per_account_inr
FROM loan_cycles lc
JOIN collection_outcomes co
    ON co.loan_id = lc.loan_id AND co.cycle_id = lc.cycle_id
WHERE lc.start_dpd_bucket != '0 (Current)'
GROUP BY lc.start_dpd_bucket
ORDER BY CASE lc.start_dpd_bucket
    WHEN '1-30' THEN 1
    WHEN '31-60' THEN 2
    WHEN '61-90' THEN 3
    WHEN '90+ (NPA)' THEN 4
END;

CREATE VIEW v_channel_kpis AS
SELECT
    co.channel,
    COUNT(*) AS accounts,
    ROUND(1.0 * SUM(co.contacted) / COUNT(*), 6) AS contactability_rate,
    ROUND(1.0 * SUM(co.rpc) / NULLIF(SUM(co.contacted), 0), 6) AS rpc_given_contact,
    ROUND(1.0 * SUM(co.ptp) / NULLIF(SUM(co.rpc), 0), 6) AS ptp_given_rpc,
    ROUND(1.0 * SUM(co.kept_ptp) / NULLIF(SUM(co.ptp), 0), 6) AS kept_ptp_rate,
    ROUND(1.0 * SUM(lc.cured_in_cycle) / COUNT(*), 6) AS cure_rate,
    ROUND(SUM(lc.amount_paid_inr) / NULLIF(SUM(lc.overdue_amount_inr), 0), 6) AS recovery_rate,
    ROUND(AVG(co.cost_inr), 2) AS avg_cost_per_account_inr,
    ROUND(SUM(co.cost_inr) / NULLIF(SUM(lc.cured_in_cycle), 0), 2) AS cost_per_cure_inr
FROM collection_outcomes co
JOIN loan_cycles lc
    ON lc.loan_id = co.loan_id AND lc.cycle_id = co.cycle_id
GROUP BY co.channel
ORDER BY accounts DESC;

-- One independent observation per loan in the A/B test (first enrolled cycle only),
-- avoiding repeated-measures correlation across cycles 5 and 6.
CREATE VIEW v_experiment_account_level AS
SELECT
    ea.loan_id,
    ea.enrollment_cycle,
    lc.cycle_month,
    ea.variant,
    ea.assigned_at,
    l.product_type,
    l.employment_type,
    l.city_tier,
    l.preferred_language,
    l.ticket_band,
    l.loan_amount_inr,
    l.credit_score,
    l.credit_score_band,
    l.emi_to_income_ratio,
    lc.months_on_book,
    lc.overdue_amount_inr,
    lc.amount_paid_inr,
    CASE WHEN lc.overdue_amount_inr > 0
         THEN lc.amount_paid_inr / lc.overdue_amount_inr
         ELSE 0.0 END AS account_recovery_ratio,
    lc.end_dpd_bucket,
    lc.cured_in_cycle,
    co.channel,
    co.attempts,
    co.contacted,
    co.rpc,
    co.ptp,
    co.kept_ptp,
    co.escalated_to_human,
    co.cost_inr
FROM experiment_assignments ea
JOIN loans l
    ON l.loan_id = ea.loan_id
JOIN loan_cycles lc
    ON lc.loan_id = ea.loan_id AND lc.cycle_id = ea.enrollment_cycle
JOIN collection_outcomes co
    ON co.loan_id = ea.loan_id AND co.cycle_id = ea.enrollment_cycle;
