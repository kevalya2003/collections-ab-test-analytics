# Data Dictionary & Simulation Notes

All data in this repository is **100% synthetic**, generated deterministically via
`data/generate_data.py` (`seed=42`). No real lender or borrower data is used.

## Tables

| Table | Grain | Description |
| --- | --- | --- |
| `loans` | 1 row per `loan_id` | Static origination attributes: product (`Personal Loan`, `Consumer Durable`, `Two-Wheeler`), employment (`Salaried`, `Self-Employed`), city tier (`Tier 1–3`), preferred language, loan amount (INR), ticket band, EMI, income, credit score, tenure, origination date. |
| `loan_cycles` | 1 row per `(loan_id, cycle_id)` | 6 monthly billing cycles (`2026-06` to `2026-11`), tracking start/end DPD days and bucket, overdue balance, amount paid, `cured_in_cycle`, and `bounced_in_cycle`. |
| `experiment_assignments` | 1 row per enrolled `loan_id` | Sticky 50/50 randomized A/B test on early-delinquency (`1-30` DPD) loans in cycles 5–6 (`2026-10`, `2026-11`): `control_human` vs `treatment_voice_ai`. Each loan is measured once (first enrolled cycle) to keep observations independent. |
| `collection_outcomes` | 1 row per delinquent `(loan_id, cycle_id)` | Operational channel, attempts, funnel outcomes (`contacted`, `rpc`, `ptp`, `kept_ptp`), `escalated_to_human`, and variable cost in INR. |

## Intentional Realism & Trade-offs

- **State continuity:** Non-cured delinquent loans roll forward ~30 days across cycles (with partial payers occasionally holding their bucket).
- **Heterogeneous treatment effect:** The simulated Voice AI agent has higher contactability and much lower unit cost, strong cure lift on smaller/salaried loans, and slight headwind on large (`>₹1.5L`) self-employed loans where human negotiation matters — producing a nuanced hybrid-rollout recommendation rather than an unrealistic uniform win.
- **Unobserved borrower resilience:** A latent variable affects bounce/cure propensity so ML models face realistic irreducible uncertainty (no synthetic ~0.99 AUC artifacts).
