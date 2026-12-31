"""Statistical inference and economic evaluation for the Voice AI vs Human A/B test."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _two_proportion_test(
    s_ctrl: int,
    n_ctrl: int,
    s_trt: int,
    n_trt: int,
    alpha: float = 0.05,
) -> dict[str, float | bool]:
    """Two-sided pooled z-test + unpooled Wald 95% CI + chi-square cross-check."""
    p_ctrl = s_ctrl / n_ctrl
    p_trt = s_trt / n_trt
    diff = p_trt - p_ctrl
    rel_lift = (diff / p_ctrl) if p_ctrl > 0 else float("nan")

    p_pool = (s_ctrl + s_trt) / (n_ctrl + n_trt)
    se_pool = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_ctrl + 1.0 / n_trt))
    z_stat = (diff / se_pool) if se_pool > 0 else 0.0
    p_val_z = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    se_unpooled = np.sqrt(
        (p_ctrl * (1.0 - p_ctrl) / n_ctrl) + (p_trt * (1.0 - p_trt) / n_trt)
    )
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
    ci_low = diff - z_crit * se_unpooled
    ci_high = diff + z_crit * se_unpooled

    table = np.array([[s_ctrl, n_ctrl - s_ctrl], [s_trt, n_trt - s_trt]])
    _, p_val_chi2, _, _ = stats.chi2_contingency(table, correction=False)

    return {
        "n_control": int(n_ctrl),
        "n_treatment": int(n_trt),
        "success_control": int(s_ctrl),
        "success_treatment": int(s_trt),
        "rate_control": float(p_ctrl),
        "rate_treatment": float(p_trt),
        "abs_lift": float(diff),
        "rel_lift": float(rel_lift),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "z_stat": float(z_stat),
        "p_value_z": p_val_z,
        "p_value_chi2": float(p_val_chi2),
        "significant_0_05": bool(p_val_z < alpha),
    }


def _bootstrap_diff_ci(
    ctrl: np.ndarray,
    trt: np.ndarray,
    n_boot: int = 4000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Vectorized percentile bootstrap CI for difference in means (treatment - control)."""
    rng = np.random.default_rng(seed)
    n_c, n_t = len(ctrl), len(trt)
    diffs = np.empty(n_boot, dtype=float)
    batch = 500
    for start in range(0, n_boot, batch):
        size = min(batch, n_boot - start)
        idx_c = rng.integers(0, n_c, size=(size, n_c))
        idx_t = rng.integers(0, n_t, size=(size, n_t))
        diffs[start : start + size] = trt[idx_t].mean(axis=1) - ctrl[idx_c].mean(axis=1)
    lo, hi = np.percentile(diffs, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def _continuous_metric_test(
    ctrl: np.ndarray,
    trt: np.ndarray,
    seed: int = 42,
) -> dict[str, float | bool]:
    mean_c = float(np.mean(ctrl))
    mean_t = float(np.mean(trt))
    diff = mean_t - mean_c
    welch_stat, welch_p = stats.ttest_ind(trt, ctrl, equal_var=False)
    mwu_stat, mwu_p = stats.mannwhitneyu(trt, ctrl, alternative="two-sided")
    ci_low, ci_high = _bootstrap_diff_ci(ctrl, trt, n_boot=4000, seed=seed)
    return {
        "mean_control": mean_c,
        "mean_treatment": mean_t,
        "median_control": float(np.median(ctrl)),
        "median_treatment": float(np.median(trt)),
        "abs_diff": float(diff),
        "rel_lift": float(diff / mean_c) if mean_c != 0 else float("nan"),
        "bootstrap_ci_95_low": ci_low,
        "bootstrap_ci_95_high": ci_high,
        "welch_t_stat": float(welch_stat),
        "welch_p_value": float(welch_p),
        "mann_whitney_u": float(mwu_stat),
        "mann_whitney_p_value": float(mwu_p),
        "significant_0_05": bool(ci_low > 0 or ci_high < 0),
    }


def _bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjustment for multiple hypothesis tests."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = order[rank_idx]
        rank = rank_idx + 1
        val = min(prev, p_values[orig_idx] * m / rank)
        adjusted[orig_idx] = val
        prev = val
    return [float(x) for x in adjusted]


def compute_mde_and_power(
    p_ctrl: float,
    n_ctrl: int,
    n_trt: int,
    observed_lift: float,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, float]:
    """Minimum detectable effect (absolute pp) and achieved power (normal approx)."""
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(target_power)
    se = np.sqrt(p_ctrl * (1.0 - p_ctrl) * (1.0 / n_ctrl + 1.0 / n_trt))
    mde_abs = float((z_alpha + z_beta) * se)

    # Achieved power for the observed lift (two-sided)
    se_alt = np.sqrt(
        (p_ctrl * (1.0 - p_ctrl) / n_ctrl)
        + ((p_ctrl + observed_lift) * (1.0 - (p_ctrl + observed_lift)) / n_trt)
    )
    achieved_power = float(
        stats.norm.cdf((abs(observed_lift) / se_alt) - z_alpha)
        + stats.norm.cdf((-abs(observed_lift) / se_alt) - z_alpha)
    )
    return {
        "alpha": alpha,
        "target_power": target_power,
        "mde_absolute": mde_abs,
        "mde_relative": float(mde_abs / p_ctrl) if p_ctrl > 0 else float("nan"),
        "achieved_power_at_observed_lift": achieved_power,
    }


def check_srm(df: pd.DataFrame, expected_ratio: float = 0.5) -> dict[str, Any]:
    counts = df["variant"].value_counts()
    n_ctrl = int(counts.get("control_human", 0))
    n_trt = int(counts.get("treatment_voice_ai", 0))
    total = n_ctrl + n_trt
    expected = np.array([total * (1.0 - expected_ratio), total * expected_ratio])
    observed = np.array([n_ctrl, n_trt])
    chi2, p_val = stats.chisquare(observed, f_exp=expected)
    return {
        "n_control": n_ctrl,
        "n_treatment": n_trt,
        "total": total,
        "share_treatment": float(n_trt / total) if total else 0.0,
        "chi2_stat": float(chi2),
        "p_value": float(p_val),
        "srm_passed": bool(p_val >= 0.001),
    }


def check_covariate_balance(df: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    ctrl = df[df["variant"] == "control_human"]
    trt = df[df["variant"] == "treatment_voice_ai"]

    numeric_checks: list[dict[str, Any]] = []
    for col in ("credit_score", "overdue_amount_inr", "emi_to_income_ratio", "months_on_book"):
        c_vals = ctrl[col].to_numpy(dtype=float)
        t_vals = trt[col].to_numpy(dtype=float)
        pooled_sd = np.sqrt(0.5 * (np.var(c_vals, ddof=1) + np.var(t_vals, ddof=1)))
        smd = float((np.mean(t_vals) - np.mean(c_vals)) / pooled_sd) if pooled_sd > 0 else 0.0
        _, p_val = stats.ttest_ind(t_vals, c_vals, equal_var=False)
        numeric_checks.append(
            {
                "feature": col,
                "mean_control": float(np.mean(c_vals)),
                "mean_treatment": float(np.mean(t_vals)),
                "smd": smd,
                "p_value": float(p_val),
                "balanced": bool(abs(smd) < 0.05),
            }
        )

    categorical_checks: list[dict[str, Any]] = []
    for col in ("ticket_band", "employment_type", "product_type", "city_tier"):
        ct = pd.crosstab(df["variant"], df[col])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        categorical_checks.append(
            {
                "feature": col,
                "chi2_stat": float(chi2),
                "dof": int(dof),
                "p_value": float(p_val),
                "balanced": bool(p_val >= 0.05),
            }
        )

    return {"numeric": numeric_checks, "categorical": categorical_checks}


def segment_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Compute heterogeneous treatment effects on cure rate & net recovery with BH FDR."""
    rows: list[dict[str, Any]] = []
    dims = [
        ("ticket_band", ["<50k", "50k-1.5L", ">1.5L"]),
        ("employment_type", ["Salaried", "Self-Employed"]),
        ("product_type", ["Consumer Durable", "Two-Wheeler", "Personal Loan"]),
        ("city_tier", ["Tier 1", "Tier 2", "Tier 3"]),
    ]

    for dim, order in dims:
        for val in order:
            sub = df[df[dim] == val]
            c = sub[sub["variant"] == "control_human"]
            t = sub[sub["variant"] == "treatment_voice_ai"]
            res = _two_proportion_test(
                int(c["cured_in_cycle"].sum()),
                len(c),
                int(t["cured_in_cycle"].sum()),
                len(t),
            )
            net_c = float((c["amount_paid_inr"] - c["cost_inr"]).mean())
            net_t = float((t["amount_paid_inr"] - t["cost_inr"]).mean())
            rows.append(
                {
                    "dimension": dim,
                    "segment": val,
                    **res,
                    "escalation_rate_treatment": float(t["escalated_to_human"].mean()),
                    "avg_cost_control_inr": float(c["cost_inr"].mean()),
                    "avg_cost_treatment_inr": float(t["cost_inr"].mean()),
                    "avg_net_recovery_control_inr": net_c,
                    "avg_net_recovery_treatment_inr": net_t,
                    "net_recovery_lift_inr": net_t - net_c,
                }
            )

    # Interaction matrix: ticket_band x employment_type (key decision table)
    for ticket in ["<50k", "50k-1.5L", ">1.5L"]:
        for emp in ["Salaried", "Self-Employed"]:
            sub = df[(df["ticket_band"] == ticket) & (df["employment_type"] == emp)]
            c = sub[sub["variant"] == "control_human"]
            t = sub[sub["variant"] == "treatment_voice_ai"]
            res = _two_proportion_test(
                int(c["cured_in_cycle"].sum()),
                len(c),
                int(t["cured_in_cycle"].sum()),
                len(t),
            )
            net_c = float((c["amount_paid_inr"] - c["cost_inr"]).mean())
            net_t = float((t["amount_paid_inr"] - t["cost_inr"]).mean())
            rows.append(
                {
                    "dimension": "ticket_x_employment",
                    "segment": f"{ticket} | {emp}",
                    **res,
                    "escalation_rate_treatment": float(t["escalated_to_human"].mean()),
                    "avg_cost_control_inr": float(c["cost_inr"].mean()),
                    "avg_cost_treatment_inr": float(t["cost_inr"].mean()),
                    "avg_net_recovery_control_inr": net_c,
                    "avg_net_recovery_treatment_inr": net_t,
                    "net_recovery_lift_inr": net_t - net_c,
                }
            )

    out = pd.DataFrame(rows)
    out["p_value_fdr_bh"] = _bh_adjust(out["p_value_z"].tolist())
    out["significant_fdr_0_05"] = out["p_value_fdr_bh"] < 0.05
    return out


def analyze_experiment(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run the full A/B test evaluation and return summary dict + segment DataFrame."""
    ctrl = df[df["variant"] == "control_human"]
    trt = df[df["variant"] == "treatment_voice_ai"]

    srm = check_srm(df)
    balance = check_covariate_balance(df)

    binary_metrics = {
        "cure_rate": _two_proportion_test(
            int(ctrl["cured_in_cycle"].sum()),
            len(ctrl),
            int(trt["cured_in_cycle"].sum()),
            len(trt),
        ),
        "contactability_rate": _two_proportion_test(
            int(ctrl["contacted"].sum()),
            len(ctrl),
            int(trt["contacted"].sum()),
            len(trt),
        ),
        "rpc_given_contact": _two_proportion_test(
            int(ctrl["rpc"].sum()),
            int(ctrl["contacted"].sum()),
            int(trt["rpc"].sum()),
            int(trt["contacted"].sum()),
        ),
        "ptp_given_rpc": _two_proportion_test(
            int(ctrl["ptp"].sum()),
            int(ctrl["rpc"].sum()),
            int(trt["ptp"].sum()),
            int(trt["rpc"].sum()),
        ),
        "kept_ptp_rate": _two_proportion_test(
            int(ctrl["kept_ptp"].sum()),
            int(ctrl["ptp"].sum()),
            int(trt["kept_ptp"].sum()),
            int(trt["ptp"].sum()),
        ),
    }

    continuous_metrics = {
        "amount_paid_per_loan_inr": _continuous_metric_test(
            ctrl["amount_paid_inr"].to_numpy(dtype=float),
            trt["amount_paid_inr"].to_numpy(dtype=float),
            seed=42,
        ),
        "cost_per_loan_inr": _continuous_metric_test(
            ctrl["cost_inr"].to_numpy(dtype=float),
            trt["cost_inr"].to_numpy(dtype=float),
            seed=43,
        ),
        "net_recovery_per_loan_inr": _continuous_metric_test(
            (ctrl["amount_paid_inr"] - ctrl["cost_inr"]).to_numpy(dtype=float),
            (trt["amount_paid_inr"] - trt["cost_inr"]).to_numpy(dtype=float),
            seed=44,
        ),
    }

    power = compute_mde_and_power(
        p_ctrl=binary_metrics["cure_rate"]["rate_control"],
        n_ctrl=len(ctrl),
        n_trt=len(trt),
        observed_lift=binary_metrics["cure_rate"]["abs_lift"],
    )

    cost_per_cure_ctrl = float(ctrl["cost_inr"].sum() / ctrl["cured_in_cycle"].sum())
    cost_per_cure_trt = float(trt["cost_inr"].sum() / trt["cured_in_cycle"].sum())
    w_rec_ctrl = float(ctrl["amount_paid_inr"].sum() / ctrl["overdue_amount_inr"].sum())
    w_rec_trt = float(trt["amount_paid_inr"].sum() / trt["overdue_amount_inr"].sum())
    escalation_rate = float(trt["escalated_to_human"].mean())

    # Phase 1 conservative hybrid rollout: route only segments with FDR-significant
    # positive cure lift (q < 0.05) AND positive net recovery lift per loan.
    seg_df = segment_effects(df)
    matrix = seg_df[seg_df["dimension"] == "ticket_x_employment"].copy()
    ai_segments = matrix[
        (matrix["abs_lift"] > 0.0)
        & (matrix["p_value_fdr_bh"] < 0.05)
        & (matrix["net_recovery_lift_inr"] > 0.0)
    ]["segment"].tolist()

    # Portfolio-scale net value per 100k 1-30 DPD accounts
    all_net_lift = continuous_metrics["net_recovery_per_loan_inr"]["abs_diff"]
    all_cost_saving = -continuous_metrics["cost_per_loan_inr"]["abs_diff"]

    # Weighted hybrid lift
    hybrid_lift_sum = 0.0
    hybrid_cost_saving_sum = 0.0
    hybrid_weight_sum = 0.0
    hybrid_loan_share = 0.0
    for _, row in matrix.iterrows():
        n_seg = row["n_control"] + row["n_treatment"]
        hybrid_weight_sum += n_seg
        if row["segment"] in ai_segments:
            hybrid_loan_share += n_seg
            hybrid_lift_sum += n_seg * row["net_recovery_lift_inr"]
            hybrid_cost_saving_sum += n_seg * (
                row["avg_cost_control_inr"] - row["avg_cost_treatment_inr"]
            )
    hybrid_net_lift_per_loan = hybrid_lift_sum / hybrid_weight_sum
    hybrid_cost_saving_per_loan = hybrid_cost_saving_sum / hybrid_weight_sum
    hybrid_share = hybrid_loan_share / hybrid_weight_sum

    economics = {
        "weighted_recovery_rate_control": w_rec_ctrl,
        "weighted_recovery_rate_treatment": w_rec_trt,
        "weighted_recovery_lift": w_rec_trt - w_rec_ctrl,
        "cost_per_cure_control_inr": cost_per_cure_ctrl,
        "cost_per_cure_treatment_inr": cost_per_cure_trt,
        "cost_per_cure_reduction_pct": (cost_per_cure_ctrl - cost_per_cure_trt) / cost_per_cure_ctrl,
        "escalation_rate_treatment": escalation_rate,
        "net_recovery_lift_per_100k_all_ai_inr": all_net_lift * 100_000,
        "cost_savings_per_100k_all_ai_inr": all_cost_saving * 100_000,
        "hybrid_ai_segments": ai_segments,
        "hybrid_volume_share": float(hybrid_share),
        "hybrid_net_lift_per_loan_inr": float(hybrid_net_lift_per_loan),
        "hybrid_net_recovery_lift_per_100k_inr": float(hybrid_net_lift_per_loan * 100_000),
        "hybrid_cost_savings_per_100k_inr": float(hybrid_cost_saving_per_loan * 100_000),
    }

    summary = {
        "srm": srm,
        "balance": balance,
        "binary_metrics": binary_metrics,
        "continuous_metrics": continuous_metrics,
        "power": power,
        "economics": economics,
    }
    return summary, seg_df
