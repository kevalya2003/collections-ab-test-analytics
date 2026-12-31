# Collections Portfolio Analytics & Voice AI A/B Test

An end-to-end **SQL + Python** analytics project simulating an Indian NBFC lending collections portfolio — covering **DPD bucket roll-rate tracking**, a **randomized Voice AI vs. Human Telecaller A/B experiment (1–30 DPD)**, **automated SQL-vs-Python parity tests**, an **executive HTML review memo**, and a **leakage-free baseline self-cure propensity model**.

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![SQL](https://img.shields.io/badge/SQL-SQLite-4479A1)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E)
![Tests](https://img.shields.io/badge/Tests-11%2F11_Passing-success)
![Dataset](https://img.shields.io/badge/Dataset-100%25_Synthetic-orange)

> **Data notice:** All records (30,000 loans × 6 monthly billing cycles = 180,000 loan-months) are **100% synthetic**, generated deterministically via `data/generate_data.py` (`seed=42`). No real lender or borrower data is used.

---

## Executive Summary

Over **4,475 uniquely randomized 1–30 DPD loans** (`2,209` Human Telecaller control vs. `2,266` Multilingual Voice AI treatment), overall **cure rate increased by +4.94 pp** (`65.10% → 70.04%`, `p = 0.0004`) and **cost per cure dropped 66.5%** (`₹62.19 → ₹20.83`, including `16.2%` human escalation fallback).

**However, the data argues against a 100% blind replacement.** Mean net recovery per loan was flat (`₹4,426 → ₹4,349`, `−₹78`, bootstrap 95% CI `[−₹401, +₹256]`) even though the median rose (`₹3,028 → ₹3,235`). High-ticket (`>₹1.5L`) loans carry much larger EMIs, so small noisy cure dips there offset smaller-ticket gains in rupee-weighted totals.

### Headline Experiment Metrics

| Metric | Control (Human) | Treatment (Voice AI) | Lift / Delta | 95% CI | Test / p-value |
| --- | ---: | ---: | ---: | --- | --- |
| **Accounts (unique loans)** | 2,209 | 2,266 | 50.6% share | — | SRM χ²=0.726, `p=0.394` |
| **Contactability Rate** | 75.24% | 79.17% | **+3.93 pp** | `[+1.48, +6.39] pp` | z-test `p=0.0017` |
| **RPC \| Contact** | 77.08% | 77.26% | +0.18 pp | `[−2.62, +2.98] pp` | not significant |
| **PTP \| RPC** | 72.21% | 74.53% | +2.32 pp | `[−1.04, +5.68] pp` | not significant |
| **Kept PTP \| PTP** | 79.03% | 82.77% | **+3.74 pp** | `[+0.26, +7.23] pp` | z-test `p=0.035` |
| **Cure Rate (Primary)** | 65.10% | 70.04% | **+4.94 pp** | `[+2.20, +7.68] pp` | z-test `p=0.0004` |
| **Variable Cost / Loan** | ₹40.49 | ₹14.59 | **−₹25.90 (−64.0%)** | `[−₹26.39, −₹25.38]` | boot CI & MWU `p<0.001` |
| **Cost per Cure** | ₹62.19 | ₹20.83 | **−66.5%** | — | incl. 16.2% escalations |
| **Weighted Recovery Rate** | 65.97% | 66.44% | +0.47 pp | — | total paid / overdue |
| **Mean Net Recovery / Loan** | ₹4,426 | ₹4,349 | −₹78 | `[−₹401, +₹256]` | boot CI crosses 0 |

### Recommended Rollout Decision

**Phase-1 Hybrid Rollout** (gating on **FDR `q < 0.05` positive cure lift AND positive net recovery lift**):
- **Route to Voice AI first-touch (`40.3%` of 1–30 DPD volume):** `<50k | Salaried` (`+10.09 pp`, `q=0.0185`, `+₹346/loan`) and `50k-1.5L | Salaried` (`+6.00 pp`, `q=0.0423`, `+₹284/loan`).
- **Projected Phase-1 impact per 100k accounts:** **+₹1.23 Cr net recovery lift** (including **₹11.1 L** variable collection cost saved).
- **Phase-2 canary candidate:** `<50k | Self-Employed` (`+8.03 pp`, raw `p=0.0357`, FDR `q=0.0551`, `+₹153/loan`).
- **Keep human-led:** `>₹1.5L` cohorts where high EMI variance dominates (`>1.5L | Salaried` showed `−2.73 pp`, `−₹764/loan`).

Open [`REPORT.html`](REPORT.html) for the full standalone lender monthly review memo.

---

## Visual Walkthrough

### 1. Portfolio Roll-Rate Matrix & Monthly Trends
![DPD Roll-Rate Matrix and Monthly Trends](images/portfolio_roll_rates.png)

### 2. A/B Test Funnel & Lift Confidence Intervals
![A/B Test Funnel and Lift Confidence Intervals](images/ab_test_funnel_ci.png)

### 3. Heterogeneous Treatment Effects & Cost per Cure
![Segment Effects and Cost per Cure](images/ab_test_segments.png)

### 4. Bonus: Out-of-Time Self-Cure Baseline Model
![Self-Cure Model Evaluation](images/self_cure_model_eval.png)

---

## Bonus: Self-Cure Propensity Model (`scikit-learn`)

Built strictly on point-in-time SQL features ([`sql/05_ml_features.sql`](sql/05_ml_features.sql)) — static origination attributes plus lags from `cycle_id - 1` or earlier. All in-cycle contacts, PTPs, payments, and end-DPD columns are excluded and enforced by `tests/test_model_leakage.py`.

- **Chronological split:** Train on cycles `[2, 3, 4]` (`8,654` rows, `57.8%` cure) → Test on unseen future cycles `[5, 6]` (`5,973` rows, `59.2%` cure).

| Model | ROC-AUC | PR-AUC | Brier Score | Precision@20% | Precision@30% | Recall@30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (winner)** | **0.7144** | **0.7617** | **0.2090** | **80.8%** | **79.5%** | **40.2%** |
| HistGradientBoostingClassifier | 0.6998 | 0.7420 | 0.2127 | 78.8% | 76.6% | 38.8% |

In the held-out cycles, the top **30%** scored accounts achieve **79.5% cure rate** (vs. **59.2%** base rate — a **1.34× lift**) and capture **40.2%** of all cures (vs. `30.0%` random). The top standardized coefficients match lending intuition: `credit_score` (`+0.41`), `start_dpd_bucket_1-30` (`+0.23`), `overdue_to_income_ratio` (`−0.20`), `employment_type_Salaried` (`+0.20`), and `prior_delinquent_cycles` (`−0.19`).

---

## Key Analytical & Engineering Design Decisions

1. **Sticky loan-level randomization:** Each 1–30 DPD loan entering the experiment in cycle 5 or 6 is assigned once (`ea.enrollment_cycle = lc.cycle_id` in `v_experiment_account_level`), keeping every observation independent with zero repeated-measures correlation.
2. **Honest covariate balance reporting:** Out of 8 baseline balance checks, 6 passed cleanly while 2 showed mild chance imbalance under unstratified assignment (`months_on_book`: `SMD = +0.063, p = 0.034`; `employment_type`: `χ² p = 0.017`). `REPORT.html` surfaces this dynamically and recommends **block-stratified randomization by `ticket_band × employment_type`** in production.
3. **Multiple-testing correction:** Segment-level tests apply **Benjamini-Hochberg FDR** (`p_value_fdr_bh`) so noisy slices aren't promoted into Phase-1 rollout decisions.
4. **Skew-robust recovery testing:** Because `amount_paid_inr` and `net_recovery_per_loan_inr` are zero-inflated and heavily right-skewed, the pipeline reports **percentile bootstrap 95% CIs (4,000 resamples)** and **Mann-Whitney U** alongside Welch's t-test.
5. **SQL-vs-Python parity tests:** Every headline KPI (`cure_rate`, `contactability_rate`, `rpc`, `ptp`, `kept_ptp`, `recovery_rate`, `cost_per_cure`) is computed independently in SQLite SQL and `pandas`, with `pytest` asserting exact agreement and verifying every roll-rate matrix row sums to `1.0`.

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

collections-analytics run-all --n-loans 30000 --seed 42
pytest -v
```

Outputs generated under `results/`, `images/`, and `REPORT.html`:

- `results/portfolio_monthly_kpis.csv`, `bucket_funnel_kpis.csv`, `channel_kpis.csv`, `roll_rates.csv`
- `results/ab_test_sql_summary.csv`, `ab_test_summary.json`, `ab_test_segments.csv`
- `results/self_cure_model_summary.json`, `self_cure_decile_lift.csv`
- `images/portfolio_roll_rates.png`, `ab_test_funnel_ci.png`, `ab_test_segments.png`, `self_cure_model_eval.png`
- `REPORT.html` (standalone lender review memo)

## Repository Structure

```text
collections-ab-test-analytics/
├── .github/workflows/ci.yml        # Runs full pipeline + pytest on push/PR
├── data/
│   ├── generate_data.py            # Deterministic synthetic NBFC generator (seed=42)
│   └── README.md                   # Data dictionary & simulation assumptions
├── sql/
│   ├── 01_schema.sql               # Normalized 4-table schema with FK/CHECK constraints
│   ├── 02_kpi_views.sql            # Portfolio, bucket, channel, and account-level views
│   ├── 03_roll_rates.sql           # DPD bucket roll-rate transition matrix (CTEs + LAG/SUM OVER)
│   ├── 04_ab_test_analysis.sql     # Independent SQL summary for the A/B experiment
│   └── 05_ml_features.sql          # Leakage-free point-in-time feature table (cycle - 1 lags)
├── src/collections_analytics/
│   ├── db.py                       # SQLite loader & query runner
│   ├── ab_test.py                  # SRM, balance, z-test/chi2, bootstrap CI, FDR, power, ROI
│   ├── model.py                    # Time-split LogReg vs HistGBDT, PR-AUC, decile lift, calibration
│   ├── charts.py                   # Publication-ready matplotlib charts
│   ├── report.py                   # Dynamic executive REPORT.html generator
│   └── cli.py                      # `collections-analytics run-all` entrypoint
├── tests/                          # 11 checks: integrity, SQL/Python parity, stats, leakage guards
├── results/                        # Verified JSON/CSV artifacts
├── images/                         # Committed PNG charts
└── REPORT.html                     # Executive monthly collections review
```

## Known Limitations

- **Synthetic data:** Effects and distributions are simulated from explicit probabilistic assumptions; they illustrate methodology rather than empirical lender benchmarks.
- **Unstratified randomization:** Re-running with block stratification on `ticket_band × employment_type` and CUPED variance reduction would tighten CIs on high-ticket segments.
- **SQLite vs. warehouse:** SQL uses portable ANSI-compatible CTEs and window functions (`LAG`, `SUM OVER`, named `WINDOW` clauses) that port directly to PostgreSQL, Snowflake, or ClickHouse with minor dialect tweaks.
