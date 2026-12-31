"""Deterministic synthetic generator for an Indian NBFC lending collections portfolio.

All records are 100% synthetic — generated from explicit probabilistic rules solely
to demonstrate SQL analytics, A/B testing, validation parity checks, and leakage-free
baseline modeling. No real borrower or lender data is used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET_LABELS = ("0 (Current)", "1-30", "31-60", "61-90", "90+ (NPA)")
CYCLE_MONTHS = {
    1: "2026-06",
    2: "2026-07",
    3: "2026-08",
    4: "2026-09",
    5: "2026-10",
    6: "2026-11",
}


def dpd_to_bucket(dpd: np.ndarray) -> np.ndarray:
    return np.select(
        [dpd == 0, dpd <= 30, dpd <= 60, dpd <= 90],
        ["0 (Current)", "1-30", "31-60", "61-90"],
        default="90+ (NPA)",
    )


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def generate_loans(n_loans: int, rng: np.random.Generator) -> pd.DataFrame:
    loan_ids = np.array([f"LN{i:06d}" for i in range(1, n_loans + 1)])

    product_type = rng.choice(
        ["Personal Loan", "Consumer Durable", "Two-Wheeler"],
        size=n_loans,
        p=[0.46, 0.28, 0.26],
    )
    employment_type = rng.choice(
        ["Salaried", "Self-Employed"],
        size=n_loans,
        p=[0.62, 0.38],
    )
    city_tier = rng.choice(
        ["Tier 1", "Tier 2", "Tier 3"],
        size=n_loans,
        p=[0.38, 0.37, 0.25],
    )
    preferred_language = rng.choice(
        ["Hindi", "Marathi", "Tamil", "Telugu", "Kannada", "English"],
        size=n_loans,
        p=[0.40, 0.14, 0.11, 0.11, 0.08, 0.16],
    )

    # Product-conditioned loan amounts (INR)
    base_amt = np.where(
        product_type == "Consumer Durable",
        rng.lognormal(mean=np.log(32_000), sigma=0.42, size=n_loans),
        np.where(
            product_type == "Two-Wheeler",
            rng.lognormal(mean=np.log(78_000), sigma=0.35, size=n_loans),
            rng.lognormal(mean=np.log(145_000), sigma=0.65, size=n_loans),
        ),
    )
    loan_amount_inr = np.round(np.clip(base_amt, 12_000, 600_000), -2)

    ticket_band = np.select(
        [loan_amount_inr < 50_000, loan_amount_inr <= 150_000],
        ["<50k", "50k-1.5L"],
        default=">1.5L",
    )

    tenure_months = np.where(
        product_type == "Consumer Durable",
        rng.choice([9, 12, 18], size=n_loans, p=[0.35, 0.45, 0.20]),
        np.where(
            product_type == "Two-Wheeler",
            rng.choice([18, 24, 36], size=n_loans, p=[0.30, 0.45, 0.25]),
            rng.choice([12, 24, 36, 48], size=n_loans, p=[0.18, 0.34, 0.32, 0.16]),
        ),
    )

    # Annual flat-ish effective rate by product for plausible Indian NBFC EMIs
    annual_rate = np.where(
        product_type == "Consumer Durable",
        rng.uniform(0.14, 0.22, size=n_loans),
        np.where(
            product_type == "Two-Wheeler",
            rng.uniform(0.16, 0.24, size=n_loans),
            rng.uniform(0.18, 0.28, size=n_loans),
        ),
    )
    monthly_rate = annual_rate / 12.0
    emi_amount_inr = np.round(
        loan_amount_inr * (monthly_rate * (1 + monthly_rate) ** tenure_months)
        / ((1 + monthly_rate) ** tenure_months - 1),
        0,
    )

    # Monthly income loosely correlated with loan size & employment type
    income_mult = np.where(employment_type == "Salaried", 1.08, 1.00)
    monthly_income_inr = np.round(
        np.clip(
            emi_amount_inr * rng.uniform(2.1, 6.2, size=n_loans) * income_mult,
            16_000,
            260_000,
        ),
        -2,
    )
    emi_to_income_ratio = np.round(emi_amount_inr / monthly_income_inr, 4)

    # Credit score inversely correlated with EMI burden
    raw_score = (
        712
        - 130 * (emi_to_income_ratio - 0.25)
        + np.where(employment_type == "Salaried", 14, -8)
        + rng.normal(0, 52, size=n_loans)
    )
    credit_score = np.clip(np.round(raw_score), 520, 860).astype(int)
    credit_score_band = np.select(
        [credit_score < 650, credit_score < 700, credit_score < 750],
        ["<650", "650-699", "700-749"],
        default="750+",
    )

    # Origination 2 to 24 months prior to cycle 1 (2026-06)
    init_mob = rng.integers(2, 25, size=n_loans)
    orig_base = pd.Timestamp("2026-06-01")
    origination_date = [
        (orig_base - pd.DateOffset(months=int(m))).strftime("%Y-%m-%d")
        for m in init_mob
    ]

    return pd.DataFrame(
        {
            "loan_id": loan_ids,
            "product_type": product_type,
            "employment_type": employment_type,
            "city_tier": city_tier,
            "preferred_language": preferred_language,
            "loan_amount_inr": loan_amount_inr,
            "ticket_band": ticket_band,
            "emi_amount_inr": emi_amount_inr,
            "monthly_income_inr": monthly_income_inr,
            "emi_to_income_ratio": emi_to_income_ratio,
            "credit_score": credit_score,
            "credit_score_band": credit_score_band,
            "tenure_months": tenure_months,
            "origination_date": origination_date,
            "_init_mob": init_mob,
        }
    )


def generate_dataset(n_loans: int = 30_000, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Generate loans, loan_cycles, experiment_assignments, and collection_outcomes."""
    rng = np.random.default_rng(seed)
    loans_raw = generate_loans(n_loans, rng)
    init_mob = loans_raw["_init_mob"].to_numpy()
    loans = loans_raw.drop(columns=["_init_mob"])

    # Latent borrower resilience (unobserved in model features — creates realistic noise)
    resilience = rng.normal(0.0, 0.55, size=n_loans)
    score_z = (loans["credit_score"].to_numpy() - 700.0) / 55.0
    emi_ratio = loans["emi_to_income_ratio"].to_numpy()
    is_salaried = (loans["employment_type"].to_numpy() == "Salaried").astype(float)
    is_small = (loans["ticket_band"].to_numpy() == "<50k").astype(float)
    is_large = (loans["ticket_band"].to_numpy() == ">1.5L").astype(float)
    is_tier1 = (loans["city_tier"].to_numpy() == "Tier 1").astype(float)
    emi = loans["emi_amount_inr"].to_numpy()
    loan_ids = loans["loan_id"].to_numpy()

    # Initial cycle-1 start DPD state (realistic early-heavy Indian NBFC book)
    init_bucket_idx = rng.choice([0, 1, 2, 3, 4], size=n_loans, p=[0.74, 0.14, 0.06, 0.03, 0.03])
    current_dpd = np.select(
        [init_bucket_idx == 0, init_bucket_idx == 1, init_bucket_idx == 2, init_bucket_idx == 3],
        [0, rng.integers(5, 29, size=n_loans), rng.integers(34, 59, size=n_loans), rng.integers(64, 89, size=n_loans)],
        default=rng.integers(95, 165, size=n_loans),
    ).astype(int)

    # Track sticky experiment assignment: loan_idx -> (enrollment_cycle, variant)
    assigned_variant = np.full(n_loans, "", dtype=object)
    assigned_cycle = np.zeros(n_loans, dtype=int)
    assigned_overdue = np.zeros(n_loans, dtype=float)

    cycle_frames: list[pd.DataFrame] = []
    outcome_frames: list[pd.DataFrame] = []
    prior_delinq_count = np.zeros(n_loans, dtype=int)

    for cycle_id in range(1, 7):
        cycle_month = CYCLE_MONTHS[cycle_id]
        mob = init_mob + (cycle_id - 1)
        start_dpd = current_dpd.copy()
        start_bucket = dpd_to_bucket(start_dpd)

        # Overdue balance scales with number of missed EMIs
        missed_emis = np.select(
            [start_dpd == 0, start_dpd <= 30, start_dpd <= 60, start_dpd <= 90],
            [0.0, 1.0, 2.0, 3.0],
            default=4.0,
        )
        overdue_amt = np.round(emi * missed_emis, 2)

        # Mild seasonal stress (slightly higher bounce around festive Oct cycle)
        seasonal_stress = {1: 0.00, 2: -0.04, 3: 0.02, 4: 0.04, 5: 0.14, 6: 0.06}[cycle_id]

        # Sticky 50/50 randomized A/B assignment for 1-30 DPD loans in cycles 5 & 6
        if cycle_id in (5, 6):
            eligible = (start_bucket == "1-30") & (assigned_cycle == 0)
            elig_idx = np.flatnonzero(eligible)
            if len(elig_idx) > 0:
                draws = rng.random(len(elig_idx))
                assigned_variant[elig_idx] = np.where(draws < 0.5, "control_human", "treatment_voice_ai")
                assigned_cycle[elig_idx] = cycle_id
                assigned_overdue[elig_idx] = overdue_amt[elig_idx]

        # Channel assignment
        delinq_mask = start_dpd > 0
        channel = np.full(n_loans, "", dtype=object)
        in_exp_treatment = delinq_mask & (start_bucket == "1-30") & (assigned_variant == "treatment_voice_ai")
        in_exp_control = delinq_mask & (start_bucket == "1-30") & (assigned_variant == "control_human")

        # Non-experiment channel policy
        d_1_30_other = delinq_mask & (start_bucket == "1-30") & ~(in_exp_treatment | in_exp_control)
        channel[d_1_30_other] = np.where(
            rng.random(d_1_30_other.sum()) < 0.72, "human_telecaller", "sms_whatsapp"
        )
        channel[delinq_mask & (start_bucket == "31-60")] = "human_telecaller"
        channel[delinq_mask & ((start_bucket == "61-90") | (start_bucket == "90+ (NPA)"))] = "field_visit"
        channel[in_exp_control] = "human_telecaller"
        channel[in_exp_treatment] = "voice_ai"

        # Current -> Bounce probability
        bounce_logit = (
            -1.92
            - 0.42 * score_z
            + 1.65 * (emi_ratio - 0.25)
            - 0.30 * is_salaried
            + 0.24 * np.minimum(prior_delinq_count, 4)
            - 0.015 * np.minimum(mob, 24)
            + seasonal_stress
            - 0.55 * resilience
        )
        bounce_prob = sigmoid(bounce_logit)
        bounced = (start_dpd == 0) & (rng.random(n_loans) < bounce_prob)

        # Delinquent interaction funnel & treatment effect
        is_voice_ai = channel == "voice_ai"
        is_field = channel == "field_visit"
        is_sms = channel == "sms_whatsapp"

        # Contactability: Voice AI reaches more borrowers via smart retry windows
        contact_logit = (
            0.70
            + np.where(is_voice_ai, 0.28, 0.0)
            + np.where(is_field, 0.15, 0.0)
            + np.where(is_sms, -0.35, 0.0)
            + np.where(start_bucket == "1-30", 0.25, 0.0)
            + np.where(start_bucket == "61-90", -0.25, 0.0)
            + np.where(start_bucket == "90+ (NPA)", -0.60, 0.0)
            + 0.18 * is_tier1
            + 0.12 * is_salaried
        )
        contacted = delinq_mask & (rng.random(n_loans) < sigmoid(contact_logit))

        # RPC | contacted (Voice AI slightly lower RPC on unknown numbers)
        rpc_logit = (
            1.15
            + np.where(is_voice_ai, -0.10, 0.0)
            + np.where(is_field, 0.35, 0.0)
            + 0.15 * is_salaried
            + 0.12 * is_small
        )
        rpc = contacted & (rng.random(n_loans) < sigmoid(rpc_logit))

        # Escalations: Voice AI hands off complex/high-ticket/self-employed disputes to humans
        esc_logit = (
            -1.95
            + 0.90 * is_large
            + 0.45 * (1.0 - is_salaried)
            + 0.15 * (1.0 - is_tier1)
        )
        escalated = is_voice_ai & contacted & (rng.random(n_loans) < sigmoid(esc_logit))

        # Heterogeneous Voice AI treatment effect on cure propensity (log-odds scale):
        #   - Strong win on small-ticket (<50k) & salaried accounts (simple UPI reminders)
        #   - Modest win on mid-ticket (50k-1.5L)
        #   - Slight headwind on large-ticket (>1.5L) self-employed loans (need negotiation)
        ai_cure_delta = np.where(
            is_voice_ai,
            0.09
            + 0.24 * is_small
            + 0.11 * is_salaried
            - 0.26 * is_large
            - 0.14 * (1.0 - is_salaried) * is_large
            + 0.08 * escalated,  # escalation rescues part of the complex tail
            0.0,
        )

        # Base cure probability by bucket & borrower features
        bucket_intercept = np.select(
            [start_bucket == "1-30", start_bucket == "31-60", start_bucket == "61-90"],
            [0.32, -0.58, -1.45],
            default=-2.35,
        )
        cure_logit = (
            bucket_intercept
            + 0.48 * score_z
            - 1.45 * (emi_ratio - 0.25)
            + 0.28 * is_salaried
            + 0.14 * is_small
            - 0.16 * is_large
            - 0.22 * np.minimum(prior_delinq_count, 4)
            + np.where(contacted, 0.34, -0.15)
            + np.where(rpc, 0.20, 0.0)
            + np.where(is_sms, -0.12, 0.0)
            + ai_cure_delta
            + 0.65 * resilience
        )
        cure_prob = sigmoid(cure_logit)
        cured = delinq_mask & (rng.random(n_loans) < cure_prob)

        # Promise-to-Pay (PTP) | RPC
        ptp_logit = (
            0.18
            + np.where(cured, 1.35, -0.25)
            + np.where(is_voice_ai, 0.12 * is_small - 0.10 * is_large, 0.0)
            + 0.10 * is_salaried
        )
        ptp = rpc & (rng.random(n_loans) < sigmoid(ptp_logit))
        kept_ptp = ptp & cured

        # Partial payment for non-cured delinquent loans (~18% pay part of overdue)
        partial_mask = delinq_mask & ~cured & (rng.random(n_loans) < np.where(rpc, 0.24, 0.10))
        partial_frac = np.where(partial_mask, rng.uniform(0.15, 0.55, size=n_loans), 0.0)

        # Amount paid in cycle
        amount_paid = np.zeros(n_loans, dtype=float)
        amount_paid[start_dpd == 0] = np.where(~bounced[start_dpd == 0], emi[start_dpd == 0], 0.0)
        amount_paid[cured] = overdue_amt[cured]
        amount_paid[partial_mask] = np.round(overdue_amt[partial_mask] * partial_frac[partial_mask], 2)

        # End DPD state
        end_dpd = np.zeros(n_loans, dtype=int)
        # Current loans that bounced enter 1-30 DPD
        end_dpd[bounced] = rng.integers(5, 29, size=bounced.sum())
        # Delinquent loans that did NOT cure roll forward ~30 days (partial pays slow roll slightly for 25%)
        unpaid_delinq = delinq_mask & ~cured
        stayed_same_bucket = unpaid_delinq & partial_mask & (rng.random(n_loans) < 0.55)
        rolled = unpaid_delinq & ~stayed_same_bucket
        end_dpd[stayed_same_bucket] = start_dpd[stayed_same_bucket]
        end_dpd[rolled] = np.minimum(start_dpd[rolled] + 30, 180)
        end_bucket = dpd_to_bucket(end_dpd)

        # Operational attempts & variable costs (INR)
        attempts = np.zeros(n_loans, dtype=int)
        if is_voice_ai.any():
            attempts[is_voice_ai] = np.where(
                contacted[is_voice_ai],
                rng.integers(1, 5, size=is_voice_ai.sum()),
                rng.integers(4, 9, size=is_voice_ai.sum()),
            )
        human_mask = channel == "human_telecaller"
        if human_mask.any():
            attempts[human_mask] = np.where(
                contacted[human_mask],
                rng.integers(1, 4, size=human_mask.sum()),
                rng.integers(3, 6, size=human_mask.sum()),
            )
        if is_sms.any():
            attempts[is_sms] = rng.integers(2, 5, size=is_sms.sum())
        if is_field.any():
            attempts[is_field] = rng.integers(1, 3, size=is_field.sum())

        cost = np.zeros(n_loans, dtype=float)
        if human_mask.any():
            cost[human_mask] = np.round(28.0 + 5.0 * attempts[human_mask] + rng.uniform(-2, 2, human_mask.sum()), 2)
        if is_voice_ai.any():
            cost[is_voice_ai] = np.round(
                5.5
                + 1.3 * attempts[is_voice_ai]
                + np.where(escalated[is_voice_ai], 30.0, 0.0)
                + rng.uniform(-0.5, 0.5, is_voice_ai.sum()),
                2,
            )
        if is_sms.any():
            cost[is_sms] = np.round(1.2 + 0.6 * attempts[is_sms], 2)
        if is_field.any():
            cost[is_field] = np.round(155.0 + 38.0 * attempts[is_field] + rng.uniform(-10, 10, is_field.sum()), 2)

        cycle_frames.append(
            pd.DataFrame(
                {
                    "loan_id": loan_ids,
                    "cycle_id": cycle_id,
                    "cycle_month": cycle_month,
                    "months_on_book": mob,
                    "start_dpd_days": start_dpd,
                    "start_dpd_bucket": start_bucket,
                    "overdue_amount_inr": overdue_amt,
                    "end_dpd_days": end_dpd,
                    "end_dpd_bucket": end_bucket,
                    "amount_paid_inr": amount_paid,
                    "cured_in_cycle": cured.astype(int),
                    "bounced_in_cycle": bounced.astype(int),
                }
            )
        )

        d_idx = np.flatnonzero(delinq_mask)
        outcome_frames.append(
            pd.DataFrame(
                {
                    "loan_id": loan_ids[d_idx],
                    "cycle_id": cycle_id,
                    "channel": channel[d_idx],
                    "attempts": attempts[d_idx],
                    "contacted": contacted[d_idx].astype(int),
                    "rpc": rpc[d_idx].astype(int),
                    "ptp": ptp[d_idx].astype(int),
                    "kept_ptp": kept_ptp[d_idx].astype(int),
                    "escalated_to_human": escalated[d_idx].astype(int),
                    "cost_inr": cost[d_idx],
                }
            )
        )

        prior_delinq_count += delinq_mask.astype(int)
        current_dpd = end_dpd

    exp_idx = np.flatnonzero(assigned_cycle > 0)
    experiment_assignments = pd.DataFrame(
        {
            "loan_id": loan_ids[exp_idx],
            "enrollment_cycle": assigned_cycle[exp_idx],
            "variant": assigned_variant[exp_idx],
            "assigned_at": [f"{CYCLE_MONTHS[int(c)]}-02" for c in assigned_cycle[exp_idx]],
            "start_dpd_bucket": "1-30",
            "overdue_amount_inr": assigned_overdue[exp_idx],
        }
    )

    return {
        "loans": loans,
        "loan_cycles": pd.concat(cycle_frames, ignore_index=True),
        "experiment_assignments": experiment_assignments,
        "collection_outcomes": pd.concat(outcome_frames, ignore_index=True),
    }


def write_raw_csvs(out_dir: Path, n_loans: int = 30_000, seed: int = 42) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = generate_dataset(n_loans=n_loans, seed=seed)
    counts: dict[str, int] = {}
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
        counts[name] = len(df)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Indian NBFC collections data.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--n-loans", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    counts = write_raw_csvs(args.out_dir, n_loans=args.n_loans, seed=args.seed)
    print(f"Generated synthetic dataset in {args.out_dir} (seed={args.seed}):")
    for k, v in counts.items():
        print(f"  {k}: {v:,} rows")


if __name__ == "__main__":
    main()
