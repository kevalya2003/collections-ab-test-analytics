-- Point-in-time, leakage-free feature table for predicting self-cure in early/mid delinquency (1-60 DPD).
-- STRICT GUARANTEE: every feature uses ONLY static origination attributes or lags from cycle_id - 1 (or earlier).
-- Excluded on purpose: attempts, contacted, rpc, ptp, kept_ptp, amount_paid_inr, end_dpd_bucket from the target cycle.

WITH lagged AS (
    SELECT
        lc.loan_id,
        lc.cycle_id,
        lc.cycle_month,
        lc.months_on_book,
        lc.start_dpd_days,
        lc.start_dpd_bucket,
        lc.overdue_amount_inr,
        lc.cured_in_cycle AS target_cured,
        -- Strictly prior-cycle signals (NULL for cycle 1, so we start modeling from cycle 2 onward)
        LAG(lc.end_dpd_days, 1) OVER w AS prev_end_dpd_days,
        LAG(lc.amount_paid_inr, 1) OVER w AS prev_amount_paid_inr,
        LAG(lc.overdue_amount_inr, 1) OVER w AS prev_overdue_amount_inr,
        LAG(lc.cured_in_cycle, 1) OVER w AS prev_cured_flag,
        LAG(lc.bounced_in_cycle, 1) OVER w AS prev_bounced_flag,
        -- Cumulative count of delinquent cycles strictly BEFORE current cycle
        COALESCE(
            SUM(CASE WHEN lc.start_dpd_bucket != '0 (Current)' THEN 1 ELSE 0 END)
                OVER (PARTITION BY lc.loan_id ORDER BY lc.cycle_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
            0
        ) AS prior_delinquent_cycles,
        -- Rolling prior-cycle collection outcome (only known at end of cycle_id - 1)
        LAG(COALESCE(co.contacted, 0), 1) OVER w AS prev_contacted,
        LAG(COALESCE(co.ptp, 0), 1) OVER w AS prev_ptp
    FROM loan_cycles lc
    LEFT JOIN collection_outcomes co
        ON co.loan_id = lc.loan_id AND co.cycle_id = lc.cycle_id
    WINDOW w AS (PARTITION BY lc.loan_id ORDER BY lc.cycle_id)
)
SELECT
    la.loan_id,
    la.cycle_id,
    la.cycle_month,
    -- Origination (static, known at t0)
    l.product_type,
    l.employment_type,
    l.city_tier,
    l.ticket_band,
    l.loan_amount_inr,
    l.emi_amount_inr,
    l.monthly_income_inr,
    l.emi_to_income_ratio,
    l.credit_score,
    l.tenure_months,
    -- Cycle-start state
    la.months_on_book,
    la.start_dpd_days,
    la.start_dpd_bucket,
    la.overdue_amount_inr,
    la.overdue_amount_inr / l.monthly_income_inr AS overdue_to_income_ratio,
    -- Lagged historical behavior (strictly <= cycle_id - 1)
    la.prev_end_dpd_days,
    CASE WHEN la.prev_overdue_amount_inr > 0
         THEN la.prev_amount_paid_inr / la.prev_overdue_amount_inr
         ELSE 1.0 END AS prev_payment_ratio,
    la.prev_cured_flag,
    la.prev_bounced_flag,
    la.prior_delinquent_cycles,
    la.prev_contacted,
    la.prev_ptp,
    -- Binary target (evaluated at end of cycle_id)
    la.target_cured
FROM lagged la
JOIN loans l
    ON l.loan_id = la.loan_id
WHERE la.cycle_id >= 2
  AND la.start_dpd_bucket IN ('1-30', '31-60')
ORDER BY la.cycle_id, la.loan_id;
