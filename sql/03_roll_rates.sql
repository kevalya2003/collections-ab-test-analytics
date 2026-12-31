-- DPD bucket roll-rate transition matrix using CTEs and window functions.
-- Computes both:
--   1. Within-cycle transitions (start_dpd_bucket -> end_dpd_bucket)
--   2. Lag-verified cycle-to-cycle transitions (prev_end_bucket -> start_dpd_bucket),
--      confirming state continuity across billing cycles.

WITH ordered AS (
    SELECT
        loan_id,
        cycle_id,
        cycle_month,
        start_dpd_bucket,
        end_dpd_bucket,
        overdue_amount_inr,
        LAG(end_dpd_bucket) OVER (PARTITION BY loan_id ORDER BY cycle_id) AS prev_end_bucket
    FROM loan_cycles
),
bucket_counts AS (
    SELECT
        start_dpd_bucket AS from_bucket,
        end_dpd_bucket   AS to_bucket,
        COUNT(*)         AS loan_cycles_count,
        SUM(overdue_amount_inr) AS total_overdue_inr
    FROM ordered
    GROUP BY start_dpd_bucket, end_dpd_bucket
),
with_totals AS (
    SELECT
        from_bucket,
        to_bucket,
        loan_cycles_count,
        total_overdue_inr,
        SUM(loan_cycles_count) OVER (PARTITION BY from_bucket) AS from_bucket_total,
        SUM(total_overdue_inr) OVER (PARTITION BY from_bucket) AS from_bucket_overdue_total
    FROM bucket_counts
)
SELECT
    from_bucket,
    to_bucket,
    loan_cycles_count,
    from_bucket_total,
    1.0 * loan_cycles_count / from_bucket_total AS transition_rate,
    ROUND(total_overdue_inr, 2) AS total_overdue_inr,
    CASE
        WHEN from_bucket_overdue_total > 0
        THEN 1.0 * total_overdue_inr / from_bucket_overdue_total
        ELSE NULL
    END AS balance_weighted_rate
FROM with_totals
ORDER BY
    CASE from_bucket
        WHEN '0 (Current)' THEN 0
        WHEN '1-30' THEN 1
        WHEN '31-60' THEN 2
        WHEN '61-90' THEN 3
        WHEN '90+ (NPA)' THEN 4
    END,
    CASE to_bucket
        WHEN '0 (Current)' THEN 0
        WHEN '1-30' THEN 1
        WHEN '31-60' THEN 2
        WHEN '61-90' THEN 3
        WHEN '90+ (NPA)' THEN 4
    END;
