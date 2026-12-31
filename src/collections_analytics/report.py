"""Generate a clean, self-contained executive HTML review memo (REPORT.html)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd


def render_report_html(
    ab_summary: dict[str, Any],
    seg_df: pd.DataFrame,
    monthly_kpis: pd.DataFrame,
    model_summary: dict[str, Any],
    deciles_df: pd.DataFrame,
    out_path: Path,
) -> None:
    srm = ab_summary["srm"]
    bm = ab_summary["binary_metrics"]
    cm = ab_summary["continuous_metrics"]
    pw = ab_summary["power"]
    ec = ab_summary["economics"]

    cure = bm["cure_rate"]
    cont = bm["contactability_rate"]
    kept = bm["kept_ptp_rate"]
    net = cm["net_recovery_per_loan_inr"]
    cost = cm["cost_per_loan_inr"]

    # Segment rows (ticket x employment)
    seg_rows_html = []
    mat = seg_df[seg_df["dimension"] == "ticket_x_employment"].sort_values("abs_lift", ascending=False)
    for _, r in mat.iterrows():
        lift_pp = r["abs_lift"] * 100
        badge_cls = "pos" if lift_pp >= 0 else "neg"
        route = "Voice AI (Hybrid)" if r["segment"] in ec["hybrid_ai_segments"] else "Human Telecaller"
        sig_label = "Yes" if r["significant_fdr_0_05"] else "No"
        seg_rows_html.append(
            f"""
            <tr>
              <td>{html.escape(r['segment'])}</td>
              <td class="num">{int(r['n_control'] + r['n_treatment']):,}</td>
              <td class="num">{r['rate_control']*100:.1f}%</td>
              <td class="num">{r['rate_treatment']*100:.1f}%</td>
              <td class="num {badge_cls}">{lift_pp:+.2f} pp</td>
              <td class="num">{r['p_value_fdr_bh']:.4f} ({sig_label})</td>
              <td class="num">{r['escalation_rate_treatment']*100:.1f}%</td>
              <td class="num">₹{r['net_recovery_lift_inr']:+,.0f}</td>
              <td><span class="pill {'pill-ai' if 'AI' in route else 'pill-hu'}">{route}</span></td>
            </tr>"""
        )

    # Monthly portfolio rows
    month_rows_html = []
    for _, r in monthly_kpis.iterrows():
        month_rows_html.append(
            f"""
            <tr>
              <td>{html.escape(r['cycle_month'])}</td>
              <td class="num">{int(r['total_loans']):,}</td>
              <td class="num">{int(r['delinquent_start_loans']):,}</td>
              <td class="num">{r['bounce_rate']*100:.2f}%</td>
              <td class="num">{r['contactability_rate']*100:.1f}%</td>
              <td class="num">{r['cure_rate']*100:.2f}%</td>
              <td class="num">{r['recovery_rate']*100:.2f}%</td>
              <td class="num">₹{r['cost_per_cure_inr']:,.1f}</td>
            </tr>"""
        )

    # Model table
    lr = model_summary["models"]["logistic_regression"]
    hg = model_summary["models"]["hist_gradient_boosting"]
    sp = model_summary["split"]
    winner_label = "HistGradientBoosting" if model_summary["winner"] == "hist_gradient_boosting" else "Logistic Regression"

    num_unbal = [c for c in ab_summary["balance"]["numeric"] if not c["balanced"]]
    cat_unbal = [c for c in ab_summary["balance"]["categorical"] if not c["balanced"]]
    n_checks = len(ab_summary["balance"]["numeric"]) + len(ab_summary["balance"]["categorical"])
    n_passed = n_checks - len(num_unbal) - len(cat_unbal)
    imbal_parts = [f"<code>{c['feature']}</code> (SMD={c['smd']:+.3f}, p={c['p_value']:.3f})" for c in num_unbal]
    imbal_parts += [f"<code>{c['feature']}</code> (χ² p={c['p_value']:.3f})" for c in cat_unbal]
    balance_note = (
        f"All {n_checks} baseline balance checks passed."
        if not imbal_parts
        else f"{n_passed}/{n_checks} passed; minor chance imbalance on {', '.join(imbal_parts)} — "
             "recommend block-stratified randomization by <code>ticket_band × employment_type</code> in production."
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Collections Portfolio &amp; Voice AI A/B Test — Executive Review</title>
<style>
  :root {{
    --navy: #0f172a; --slate: #475569; --border: #e2e8f0; --bg: #f8fafc;
    --teal: #0d9488; --teal-bg: #f0fdfa; --coral: #dc2626; --coral-bg: #fef2f2;
    --blue: #2563eb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0; background: var(--bg); color: var(--navy); line-height: 1.5;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 32px 24px 64px; }}
  .hero {{
    background: var(--navy); color: #fff; padding: 28px 32px; border-radius: 12px;
    margin-bottom: 24px;
  }}
  .tag {{
    display: inline-block; font-size: 11px; text-transform: uppercase; letter-spacing: .08em;
    background: rgba(255,255,255,.14); padding: 4px 10px; border-radius: 99px; margin-bottom: 10px;
  }}
  h1 {{ margin: 0 0 8px; font-size: 28px; }}
  .hero p {{ margin: 0; color: #cbd5e1; max-width: 780px; }}
  .grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 24px;
  }}
  .card {{
    background: #fff; border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--slate); text-transform: uppercase; letter-spacing: .04em; }}
  .kpi-val {{ font-size: 26px; font-weight: 700; margin: 4px 0 2px; }}
  .kpi-sub {{ font-size: 12.5px; color: var(--slate); }}
  section {{
    background: #fff; border: 1px solid var(--border); border-radius: 10px;
    padding: 22px 26px; margin-bottom: 20px;
  }}
  h2 {{ margin: 0 0 12px; font-size: 19px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 10px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #f1f5f9; font-size: 12px; text-transform: uppercase; color: var(--slate); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pos {{ color: var(--teal); font-weight: 600; }}
  .neg {{ color: var(--coral); font-weight: 600; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11.5px; font-weight: 600; }}
  .pill-ai {{ background: var(--teal-bg); color: var(--teal); border: 1px solid #99f6e4; }}
  .pill-hu {{ background: var(--coral-bg); color: var(--coral); border: 1px solid #fecaca; }}
  .callout {{
    background: var(--teal-bg); border-left: 4px solid var(--teal); padding: 14px 16px;
    border-radius: 6px; margin: 12px 0; font-size: 14px;
  }}
  img {{ width: 100%; height: auto; border: 1px solid var(--border); border-radius: 8px; margin-top: 12px; }}
  .foot {{ font-size: 12px; color: var(--slate); text-align: center; margin-top: 28px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <span class="tag">Synthetic NBFC Dataset · Monthly Collections Review</span>
    <h1>Voice AI vs. Human Telecaller — Early-Delinquency (1–30 DPD) Experiment</h1>
    <p>Independent SQL + Python statistical evaluation across {srm['total']:,} uniquely randomized loans,
       portfolio roll-rate diagnostics over 6 monthly cycles (2026-06 to 2026-11), and an out-of-time baseline
       self-cure propensity model.</p>
  </div>

  <div class="grid">
    <div class="card">
      <div class="kpi-label">Cure-Rate Lift (Overall)</div>
      <div class="kpi-val {'pos' if cure['abs_lift']>=0 else 'neg'}">{cure['abs_lift']*100:+.2f} pp</div>
      <div class="kpi-sub">{cure['rate_control']*100:.2f}% → {cure['rate_treatment']*100:.2f}% (p={cure['p_value_z']:.4f})</div>
    </div>
    <div class="card">
      <div class="kpi-label">Contactability Lift</div>
      <div class="kpi-val pos">{cont['abs_lift']*100:+.2f} pp</div>
      <div class="kpi-sub">{cont['rate_control']*100:.1f}% → {cont['rate_treatment']*100:.1f}% (95% CI [{cont['ci_95_low']*100:+.1f}, {cont['ci_95_high']*100:+.1f}])</div>
    </div>
    <div class="card">
      <div class="kpi-label">Cost per Cure Reduction</div>
      <div class="kpi-val pos">{ec['cost_per_cure_reduction_pct']*100:.1f}%</div>
      <div class="kpi-sub">₹{ec['cost_per_cure_control_inr']:.1f} → ₹{ec['cost_per_cure_treatment_inr']:.1f} (incl. {ec['escalation_rate_treatment']*100:.1f}% escalation)</div>
    </div>
    <div class="card">
      <div class="kpi-label">Net Recovery Lift / Loan</div>
      <div class="kpi-val {'pos' if net['abs_diff']>=0 else 'neg'}">₹{net['abs_diff']:+,.0f}</div>
      <div class="kpi-sub">Median: ₹{net['median_control']:,.0f} → ₹{net['median_treatment']:,.0f} | 95% boot CI [₹{net['bootstrap_ci_95_low']:+,.0f}, ₹{net['bootstrap_ci_95_high']:+,.0f}]</div>
    </div>
  </div>

  <section>
    <h2>1. Executive Recommendation</h2>
    <div class="callout">
      <strong>Recommend a Hybrid Phased Rollout (not 100% blind replacement).</strong>
      Deploy the multilingual Voice AI agent as first-touch on Phase-1 FDR-validated segments (<strong>{len(ec['hybrid_ai_segments'])} of 6</strong>
      ticket × employment segments; {ec['hybrid_volume_share']*100:.1f}% of early-delinquency volume:
      {html.escape(', '.join(ec['hybrid_ai_segments']))}), while keeping human telecallers on large/self-employed cohorts
      where rupee-weighted variance is high. Projected Phase-1 hybrid impact per 100,000 1–30 DPD accounts:
      <strong>₹{ec['hybrid_net_recovery_lift_per_100k_inr']/1e7:.2f} Cr</strong> net recovery lift
      (incl. <strong>₹{ec['hybrid_cost_savings_per_100k_inr']/1e5:.1f} L</strong> collection cost saved).
    </div>
    <ul>
      <li><strong>Why not 100% rollout?</strong> Overall cure rate rises significantly (+{cure['abs_lift']*100:.2f} pp, p={cure['p_value_z']:.4f}), yet mean net recovery/loan is flat (₹{net['abs_diff']:+,.0f}, CI crosses 0) because high-ticket &gt;₹1.5L loans carry larger EMIs and show noisy/negative point estimates — wiping out small-ticket gains in rupee-weighted totals.</li>
      <li><strong>Validity &amp; balance checks:</strong> SRM check χ²={srm['chi2_stat']:.3f} (p={srm['p_value']:.4f}; {srm['n_control']:,} control vs {srm['n_treatment']:,} treatment), sticky loan-level randomization. {balance_note}</li>
      <li><strong>Power &amp; sensitivity:</strong> 80% power MDE = {pw['mde_absolute']*100:.2f} pp (α=0.05, two-sided); achieved power at observed lift = {pw['achieved_power_at_observed_lift']*100:.1f}%.</li>
      <li><strong>Decision risks to monitor:</strong> Kept-PTP rate delta ({kept['abs_lift']*100:+.2f} pp, p={kept['p_value_z']:.4f}), customer complaints/opt-outs, escalation queue capacity ({ec['escalation_rate_treatment']*100:.1f}% fallback), and novelty decay over 4–6 weeks post-rollout.</li>
    </ul>
  </section>

  <section>
    <h2>2. Portfolio Health &amp; DPD Roll-Rate Matrix</h2>
    <table>
      <thead>
        <tr>
          <th>Cycle</th><th class="num">Total Loans</th><th class="num">Delinquent Start</th>
          <th class="num">Bounce Rate</th><th class="num">Contactability</th>
          <th class="num">Cure Rate</th><th class="num">Recovery Rate</th><th class="num">Cost / Cure</th>
        </tr>
      </thead>
      <tbody>{''.join(month_rows_html)}</tbody>
    </table>
    <img src="images/portfolio_roll_rates.png" alt="DPD Roll-Rate Matrix and Monthly Trends" />
  </section>

  <section>
    <h2>3. A/B Test Funnel &amp; Segment-Level Effects</h2>
    <p>Variable cost per loan dropped from <strong>₹{cost['mean_control']:.2f}</strong> (human) to
       <strong>₹{cost['mean_treatment']:.2f}</strong> (Voice AI incl. human escalation fallback).
       However, treatment effects diverge strongly by ticket size and employment type:</p>
    <img src="images/ab_test_funnel_ci.png" alt="A/B Test Funnel and Lift Confidence Intervals" />
    <img src="images/ab_test_segments.png" alt="Segment Effects and Cost per Cure" />
    <table>
      <thead>
        <tr>
          <th>Ticket × Employment</th><th class="num">Loans</th><th class="num">Ctrl Cure</th>
          <th class="num">AI Cure</th><th class="num">Lift</th><th class="num">FDR q-value</th>
          <th class="num">Escalation</th><th class="num">Net Rec Lift/Loan</th><th>Recommended Route</th>
        </tr>
      </thead>
      <tbody>{''.join(seg_rows_html)}</tbody>
    </table>
  </section>

  <section>
    <h2>4. Bonus: Out-of-Time Baseline Self-Cure Model</h2>
    <p>Trained strictly on point-in-time SQL features (<code>sql/05_ml_features.sql</code>) over cycles
       {sp['train_cycles']} ({sp['train_rows']:,} rows, {sp['train_positive_rate']*100:.1f}% cure) and evaluated on
       unseen future cycles {sp['test_cycles']} ({sp['test_rows']:,} rows, {sp['test_positive_rate']*100:.1f}% cure).
       All in-cycle interaction and payment outcome columns are excluded and guarded by automated tests.</p>
    <table>
      <thead>
        <tr>
          <th>Model</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th>
          <th class="num">Brier Score</th><th class="num">Precision@20%</th>
          <th class="num">Precision@30%</th><th class="num">Recall@30%</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Logistic Regression (baseline)</td>
          <td class="num">{lr['roc_auc']:.4f}</td><td class="num">{lr['pr_auc']:.4f}</td>
          <td class="num">{lr['brier_score']:.4f}</td><td class="num">{lr['precision_at_20pct']*100:.1f}%</td>
          <td class="num">{lr['precision_at_30pct']*100:.1f}%</td><td class="num">{lr['recall_at_30pct']*100:.1f}%</td>
        </tr>
        <tr>
          <td>HistGradientBoostingClassifier</td>
          <td class="num">{hg['roc_auc']:.4f}</td><td class="num">{hg['pr_auc']:.4f}</td>
          <td class="num">{hg['brier_score']:.4f}</td><td class="num">{hg['precision_at_20pct']*100:.1f}%</td>
          <td class="num">{hg['precision_at_30pct']*100:.1f}%</td><td class="num">{hg['recall_at_30pct']*100:.1f}%</td>
        </tr>
      </tbody>
    </table>
    <p>Selected model by PR-AUC: <strong>{winner_label}</strong>. Calling the top <strong>30%</strong> scored accounts captures
       <strong>{model_summary['top_30pct_capture_rate']*100:.1f}%</strong> of all cures in the held-out cycles.</p>
    <img src="images/self_cure_model_eval.png" alt="Self-Cure Model Evaluation" />
  </section>

  <div class="foot">
    Generated automatically from verified SQLite &amp; Python outputs · All data is synthetic (seed=42) · Kevalya Gupta
  </div>
</div>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
