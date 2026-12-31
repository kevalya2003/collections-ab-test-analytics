-- Normalized relational schema for synthetic Indian NBFC collections portfolio
-- and the early-delinquency (1-30 DPD) Voice AI vs Human Telecaller A/B experiment.

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS collection_outcomes;
DROP TABLE IF EXISTS experiment_assignments;
DROP TABLE IF EXISTS loan_cycles;
DROP TABLE IF EXISTS loans;

CREATE TABLE loans (
    loan_id             TEXT PRIMARY KEY,
    product_type        TEXT NOT NULL CHECK (product_type IN ('Personal Loan', 'Consumer Durable', 'Two-Wheeler')),
    employment_type     TEXT NOT NULL CHECK (employment_type IN ('Salaried', 'Self-Employed')),
    city_tier           TEXT NOT NULL CHECK (city_tier IN ('Tier 1', 'Tier 2', 'Tier 3')),
    preferred_language  TEXT NOT NULL,
    loan_amount_inr     REAL NOT NULL CHECK (loan_amount_inr > 0),
    ticket_band         TEXT NOT NULL CHECK (ticket_band IN ('<50k', '50k-1.5L', '>1.5L')),
    emi_amount_inr      REAL NOT NULL CHECK (emi_amount_inr > 0),
    monthly_income_inr  REAL NOT NULL CHECK (monthly_income_inr > 0),
    emi_to_income_ratio REAL NOT NULL CHECK (emi_to_income_ratio > 0),
    credit_score        INTEGER NOT NULL CHECK (credit_score BETWEEN 300 AND 900),
    credit_score_band   TEXT NOT NULL CHECK (credit_score_band IN ('<650', '650-699', '700-749', '750+')),
    tenure_months       INTEGER NOT NULL CHECK (tenure_months > 0),
    origination_date    TEXT NOT NULL
);

CREATE TABLE loan_cycles (
    loan_id           TEXT NOT NULL REFERENCES loans(loan_id),
    cycle_id          INTEGER NOT NULL CHECK (cycle_id BETWEEN 1 AND 6),
    cycle_month       TEXT NOT NULL,
    months_on_book    INTEGER NOT NULL CHECK (months_on_book >= 0),
    start_dpd_days    INTEGER NOT NULL CHECK (start_dpd_days >= 0),
    start_dpd_bucket  TEXT NOT NULL CHECK (start_dpd_bucket IN ('0 (Current)', '1-30', '31-60', '61-90', '90+ (NPA)')),
    overdue_amount_inr REAL NOT NULL CHECK (overdue_amount_inr >= 0),
    end_dpd_days      INTEGER NOT NULL CHECK (end_dpd_days >= 0),
    end_dpd_bucket    TEXT NOT NULL CHECK (end_dpd_bucket IN ('0 (Current)', '1-30', '31-60', '61-90', '90+ (NPA)')),
    amount_paid_inr   REAL NOT NULL CHECK (amount_paid_inr >= 0),
    cured_in_cycle    INTEGER NOT NULL CHECK (cured_in_cycle IN (0, 1)),
    bounced_in_cycle  INTEGER NOT NULL CHECK (bounced_in_cycle IN (0, 1)),
    PRIMARY KEY (loan_id, cycle_id)
);

CREATE INDEX idx_loan_cycles_cycle_bucket ON loan_cycles(cycle_id, start_dpd_bucket);

CREATE TABLE experiment_assignments (
    loan_id           TEXT PRIMARY KEY REFERENCES loans(loan_id),
    enrollment_cycle  INTEGER NOT NULL CHECK (enrollment_cycle IN (5, 6)),
    variant           TEXT NOT NULL CHECK (variant IN ('control_human', 'treatment_voice_ai')),
    assigned_at       TEXT NOT NULL,
    start_dpd_bucket  TEXT NOT NULL CHECK (start_dpd_bucket = '1-30'),
    overdue_amount_inr REAL NOT NULL CHECK (overdue_amount_inr > 0)
);

CREATE TABLE collection_outcomes (
    loan_id            TEXT NOT NULL,
    cycle_id           INTEGER NOT NULL,
    channel            TEXT NOT NULL CHECK (channel IN ('human_telecaller', 'voice_ai', 'field_visit', 'sms_whatsapp')),
    attempts           INTEGER NOT NULL CHECK (attempts >= 1),
    contacted          INTEGER NOT NULL CHECK (contacted IN (0, 1)),
    rpc                INTEGER NOT NULL CHECK (rpc IN (0, 1)),
    ptp                INTEGER NOT NULL CHECK (ptp IN (0, 1)),
    kept_ptp           INTEGER NOT NULL CHECK (kept_ptp IN (0, 1)),
    escalated_to_human INTEGER NOT NULL CHECK (escalated_to_human IN (0, 1)),
    cost_inr           REAL NOT NULL CHECK (cost_inr >= 0),
    PRIMARY KEY (loan_id, cycle_id),
    FOREIGN KEY (loan_id, cycle_id) REFERENCES loan_cycles(loan_id, cycle_id)
);

CREATE INDEX idx_outcomes_channel ON collection_outcomes(channel);
