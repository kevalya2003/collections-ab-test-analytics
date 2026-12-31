-- Headline A/B experiment summary directly from SQL (independent check against pandas).
-- Evaluates Control (Human Telecaller) vs Treatment (Multilingual Voice AI Agent)
-- across the 1-30 DPD early-delinquency cohort.

SELECT
    variant,
    COUNT(*) AS n_loans,
    ROUND(1.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 6) AS allocation_share,
    SUM(contacted) AS contacted_cnt,
    ROUND(AVG(contacted), 6) AS contactability_rate,
    SUM(rpc) AS rpc_cnt,
    ROUND(1.0 * SUM(rpc) / NULLIF(SUM(contacted), 0), 6) AS rpc_given_contact,
    SUM(ptp) AS ptp_cnt,
    ROUND(1.0 * SUM(ptp) / NULLIF(SUM(rpc), 0), 6) AS ptp_given_rpc,
    SUM(kept_ptp) AS kept_ptp_cnt,
    ROUND(1.0 * SUM(kept_ptp) / NULLIF(SUM(ptp), 0), 6) AS kept_ptp_rate,
    SUM(cured_in_cycle) AS cured_cnt,
    ROUND(AVG(cured_in_cycle), 6) AS cure_rate,
    SUM(escalated_to_human) AS escalated_cnt,
    ROUND(AVG(escalated_to_human), 6) AS escalation_rate,
    ROUND(SUM(overdue_amount_inr), 2) AS total_overdue_inr,
    ROUND(SUM(amount_paid_inr), 2) AS total_recovered_inr,
    ROUND(SUM(amount_paid_inr) / NULLIF(SUM(overdue_amount_inr), 0), 6) AS weighted_recovery_rate,
    ROUND(AVG(amount_paid_inr), 2) AS avg_recovered_per_loan_inr,
    ROUND(AVG(cost_inr), 2) AS avg_cost_per_loan_inr,
    ROUND(SUM(cost_inr) / NULLIF(SUM(cured_in_cycle), 0), 2) AS cost_per_cure_inr,
    ROUND(SUM(amount_paid_inr - cost_inr), 2) AS net_recovery_after_cost_inr,
    ROUND(AVG(amount_paid_inr - cost_inr), 2) AS avg_net_recovery_per_loan_inr,
    ROUND(AVG(credit_score), 2) AS avg_credit_score,
    ROUND(AVG(overdue_amount_inr), 2) AS avg_overdue_inr,
    ROUND(AVG(emi_to_income_ratio), 4) AS avg_emi_to_income
FROM v_experiment_account_level
GROUP BY variant
ORDER BY variant;
