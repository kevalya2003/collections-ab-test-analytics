"""Publication-ready matplotlib charts saved into images/ for README and REPORT.html."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

# Consistent, high-contrast colorblind-friendly palette
NAVY = "#1E293B"
BLUE = "#2563EB"
TEAL = "#0D9488"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"

BUCKET_ORDER = ["0 (Current)", "1-30", "31-60", "61-90", "90+ (NPA)"]


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=NAVY, labelsize=9)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)


def plot_portfolio_roll_rates(
    monthly_kpis: pd.DataFrame,
    roll_rates: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel 1: Roll-rate heatmap
    pivot = (
        roll_rates.pivot(index="from_bucket", columns="to_bucket", values="transition_rate")
        .reindex(index=BUCKET_ORDER, columns=BUCKET_ORDER, fill_value=0.0)
    )
    mat = pivot.to_numpy() * 100.0
    im = ax1.imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")

    ax1.set_xticks(range(len(BUCKET_ORDER)))
    ax1.set_xticklabels(BUCKET_ORDER, rotation=20, ha="right", fontsize=9, color=NAVY)
    ax1.set_yticks(range(len(BUCKET_ORDER)))
    ax1.set_yticklabels(BUCKET_ORDER, fontsize=9, color=NAVY)
    ax1.set_xlabel("End-of-Cycle DPD Bucket", fontsize=10, color=NAVY, labelpad=6)
    ax1.set_ylabel("Start-of-Cycle DPD Bucket", fontsize=10, color=NAVY, labelpad=6)
    ax1.set_title("DPD Bucket Roll-Rate Transition Matrix (%)", fontsize=12, fontweight="bold", color=NAVY, pad=12)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if val >= 0.05:
                txt_color = "white" if val > 52 else NAVY
                ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_color)
            else:
                ax1.text(j, i, "—", ha="center", va="center", fontsize=8, color="#94A3B8")

    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=8, colors=SLATE)
    cbar.set_label("Row Transition %", fontsize=8.5, color=SLATE)

    # Panel 2: Monthly trend (Bounce vs Cure vs Recovery)
    x = np.arange(len(monthly_kpis))
    months = monthly_kpis["cycle_month"].tolist()
    ax2.plot(x, monthly_kpis["bounce_rate"] * 100, marker="o", linewidth=2.3, color=CORAL, label="Bounce Rate (Current -> 1+)")
    ax2.plot(x, monthly_kpis["cure_rate"] * 100, marker="s", linewidth=2.3, color=TEAL, label="Cure Rate (Delinquent -> 0)")
    ax2.plot(x, monthly_kpis["recovery_rate"] * 100, marker="^", linewidth=2.3, color=BLUE, linestyle="--", label="Weighted Recovery Rate")

    # Shade experiment window (cycles 5-6)
    ax2.axvspan(3.6, 5.3, color="#E0F2FE", alpha=0.55, label="A/B Test Window")
    ax2.set_xticks(x)
    ax2.set_xticklabels(months, fontsize=9, color=NAVY)
    ax2.set_ylabel("Rate (%)", fontsize=10, color=NAVY)
    ax2.set_title("Monthly Portfolio Health Trends (Synthetic NBFC)", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    ax2.set_ylim(0, max(62, (monthly_kpis["cure_rate"].max() * 100) + 14))
    _style_ax(ax2)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2, loc="upper right")

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ab_test_funnel_ci(summary: dict[str, Any], out_path: Path) -> None:
    metrics_order = [
        ("contactability_rate", "Contactability"),
        ("rpc_given_contact", "RPC | Contact"),
        ("ptp_given_rpc", "PTP | RPC"),
        ("kept_ptp_rate", "Kept PTP | PTP"),
        ("cure_rate", "Cure Rate (Primary)"),
    ]
    bm = summary["binary_metrics"]

    labels = [lbl for _, lbl in metrics_order]
    ctrl_vals = [bm[k]["rate_control"] * 100 for k, _ in metrics_order]
    trt_vals = [bm[k]["rate_treatment"] * 100 for k, _ in metrics_order]
    lifts = [bm[k]["abs_lift"] * 100 for k, _ in metrics_order]
    ci_lo = [(bm[k]["abs_lift"] - bm[k]["ci_95_low"]) * 100 for k, _ in metrics_order]
    ci_hi = [(bm[k]["ci_95_high"] - bm[k]["abs_lift"]) * 100 for k, _ in metrics_order]
    sigs = [bm[k]["significant_0_05"] for k, _ in metrics_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel 1: Side-by-side funnel rates
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ctrl_vals, w, color=SLATE, label="Control: Human Telecaller")
    b2 = ax1.bar(x + w / 2, trt_vals, w, color=TEAL, label="Treatment: Voice AI Agent")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Rate (%)", fontsize=10, color=NAVY)
    ax1.set_ylim(0, 100)
    ax1.set_title("1-30 DPD Collections Funnel: Voice AI vs Human", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    _style_ax(ax1)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")

    # Panel 2: Lift forest plot (pp) with 95% CIs
    y = np.arange(len(labels))[::-1]
    colors = [TEAL if (l >= 0 and s) else (CORAL if (l < 0 and s) else SLATE) for l, s in zip(lifts, sigs)]
    ax2.axvline(0, color=NAVY, linewidth=1.0, linestyle="--", alpha=0.8)
    for yi, l, lo, hi, c in zip(y, lifts, ci_lo, ci_hi, colors):
        ax2.errorbar(l, yi, xerr=[[lo], [hi]], fmt="o", color=c, ecolor=c, elinewidth=2.2, capsize=4, markersize=7.5)
        ax2.text(l, yi + 0.24, f"{l:+.2f} pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c)

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.set_ylim(-0.6, len(labels) - 0.15)
    ax2.set_xlabel("Treatment − Control Lift (percentage points, 95% CI)", fontsize=9.5, color=NAVY)
    ax2.set_title("Absolute Lift & 95% Confidence Intervals", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    _style_ax(ax2)
    ax2.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.45, color="#94A3B8")
    ax2.grid(axis="y", visible=False)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ab_test_segments(seg_df: pd.DataFrame, summary: dict[str, Any], out_path: Path) -> None:
    mat = seg_df[seg_df["dimension"] == "ticket_x_employment"].copy()
    mat = mat.sort_values("abs_lift", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel 1: Heterogeneous Cure Lift by Ticket Band x Employment
    y = np.arange(len(mat))
    for i, row in mat.iterrows():
        lift = row["abs_lift"] * 100
        lo = (row["abs_lift"] - row["ci_95_low"]) * 100
        hi = (row["ci_95_high"] - row["abs_lift"]) * 100
        color = TEAL if lift > 0 else CORAL
        ax1.errorbar(lift, i, xerr=[[lo], [hi]], fmt="o", color=color, ecolor=color, elinewidth=2.4, capsize=4, markersize=8)
        fdr_tag = " *" if row["significant_fdr_0_05"] else ""
        x_txt = lift + hi + 0.45 if lift >= 0 else lift - lo - 0.45
        ha = "left" if lift >= 0 else "right"
        ax1.text(x_txt, i, f"{lift:+.1f} pp{fdr_tag}", va="center", ha=ha, fontsize=8.5, fontweight="bold", color=color)

    ax1.axvline(0, color=NAVY, linewidth=1.0, linestyle="--")
    ax1.set_yticks(y)
    ax1.set_yticklabels(mat["segment"].tolist(), fontsize=9.5, color=NAVY)
    ax1.set_xlabel("Cure-Rate Lift: Voice AI − Human (pp, 95% CI | * FDR q < 0.05)", fontsize=9.2, color=NAVY)
    ax1.set_title("Heterogeneous Treatment Effect by Segment", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    xlim_lo = min(-10.0, (mat["ci_95_low"].min() * 100) - 4.0)
    xlim_hi = max(12.0, (mat["ci_95_high"].max() * 100) + 4.0)
    ax1.set_xlim(xlim_lo, xlim_hi)
    _style_ax(ax1)
    ax1.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.45, color="#94A3B8")
    ax1.grid(axis="y", visible=False)

    # Panel 2: Cost per Cure comparison (INR)
    econ = summary["economics"]
    arms = ["Human Telecaller\n(Control)", "Voice AI + Fallback\n(Treatment)"]
    costs = [econ["cost_per_cure_control_inr"], econ["cost_per_cure_treatment_inr"]]
    bars = ax2.bar(arms, costs, width=0.52, color=[SLATE, TEAL])
    for rect, val in zip(bars, costs):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"₹{val:.1f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=NAVY)
    pct_drop = econ["cost_per_cure_reduction_pct"] * 100
    ax2.set_title(f"Cost per Cure (INR) — {pct_drop:.0f}% Lower with AI", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    ax2.set_ylabel("Variable Collection Cost / Cure (₹)", fontsize=9.5, color=NAVY)
    ax2.set_ylim(0, max(costs) * 1.28)
    _style_ax(ax2)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_self_cure_model_eval(
    model_summary: dict[str, Any],
    deciles: pd.DataFrame,
    plot_data: dict[str, Any],
    out_path: Path,
) -> None:
    y_test = plot_data["y_test"]
    p_lr = plot_data["p_logreg"]
    p_hgb = plot_data["p_hgb"]
    m_lr = model_summary["models"]["logistic_regression"]
    m_hgb = model_summary["models"]["hist_gradient_boosting"]
    base_rate = float(y_test.mean())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.7))
    fig.patch.set_facecolor("white")

    # Panel 1: Precision-Recall curves
    pr_lr, rc_lr, _ = precision_recall_curve(y_test, p_lr)
    pr_hgb, rc_hgb, _ = precision_recall_curve(y_test, p_hgb)
    ax1.plot(rc_lr, pr_lr, linewidth=2.1, color=BLUE, label=f"LogReg (PR-AUC {m_lr['pr_auc']:.3f})")
    ax1.plot(rc_hgb, pr_hgb, linewidth=2.1, color=TEAL, label=f"HistGBDT (PR-AUC {m_hgb['pr_auc']:.3f})")
    ax1.axhline(base_rate, color=SLATE, linestyle="--", linewidth=1.2, label=f"Base Rate ({base_rate:.1%})")
    ax1.set_xlabel("Recall", fontsize=9.5, color=NAVY)
    ax1.set_ylabel("Precision", fontsize=9.5, color=NAVY)
    ax1.set_title("Precision–Recall (Out-of-Time Test)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.set_ylim(0, 1.02)
    _style_ax(ax1)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left")

    # Panel 2: Decile Cure Rate + Cumulative Capture
    dec = deciles["decile"].to_numpy()
    bars = ax2.bar(dec, deciles["actual_cure_rate"] * 100, color=TEAL, alpha=0.88, label="Actual Cure Rate (%)")
    ax2.axhline(base_rate * 100, color=CORAL, linestyle="--", linewidth=1.2, label=f"Portfolio Avg ({base_rate*100:.1f}%)")
    ax2.set_xticks(dec)
    ax2.set_xlabel("Score Decile (1 = Highest Propensity)", fontsize=9.5, color=NAVY)
    ax2.set_ylabel("Actual Cure Rate (%)", fontsize=9.5, color=NAVY)
    ax2.set_title("Decile Ranking (Winner Model)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    _style_ax(ax2)

    ax2b = ax2.twinx()
    ax2b.plot(dec, deciles["cum_capture_rate"] * 100, color=NAVY, marker="o", linewidth=2.0, markersize=4.5, label="Cumulative Capture %")
    ax2b.set_ylabel("Cumulative Cures Captured (%)", fontsize=9, color=NAVY)
    ax2b.set_ylim(0, 128)
    ax2.set_ylim(0, max(105, float(deciles["actual_cure_rate"].max() * 100) + 22))
    ax2b.spines["top"].set_visible(False)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=7.6, loc="upper left", ncol=1)

    # Panel 3: Calibration Curve
    mp_lr, fp_lr = plot_data["cal_logreg"]
    mp_hgb, fp_hgb = plot_data["cal_hgb"]
    ax3.plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=1.2, label="Perfect Calibration")
    ax3.plot(mp_lr, fp_lr, marker="o", linewidth=2.0, color=BLUE, label=f"LogReg (Brier {m_lr['brier_score']:.3f})")
    ax3.plot(mp_hgb, fp_hgb, marker="s", linewidth=2.0, color=TEAL, label=f"HistGBDT (Brier {m_hgb['brier_score']:.3f})")
    ax3.set_xlabel("Mean Predicted Probability", fontsize=9.5, color=NAVY)
    ax3.set_ylabel("Observed Cure Frequency", fontsize=9.5, color=NAVY)
    ax3.set_title("Probability Calibration (10 Quantile Bins)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    _style_ax(ax3)
    ax3.legend(frameon=False, fontsize=8.3, loc="upper left")

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
