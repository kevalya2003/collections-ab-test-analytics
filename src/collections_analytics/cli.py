"""CLI orchestrator running the entire analytics pipeline end-to-end."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate_data import generate_dataset
from collections_analytics.ab_test import analyze_experiment
from collections_analytics.charts import (
    plot_ab_test_funnel_ci,
    plot_ab_test_segments,
    plot_portfolio_roll_rates,
    plot_self_cure_model_eval,
)
from collections_analytics.db import build_database, query_df, query_file_df
from collections_analytics.model import train_and_evaluate_self_cure_models
from collections_analytics.report import render_report_html


def run_all(n_loans: int = 30_000, seed: int = 42, project_root: Path = ROOT) -> None:
    sql_dir = project_root / "sql"
    data_dir = project_root / "data"
    raw_dir = data_dir / "raw"
    db_path = data_dir / "collections.db"
    results_dir = project_root / "results"
    images_dir = project_root / "images"

    raw_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Generating synthetic NBFC dataset (n_loans={n_loans:,}, seed={seed})...")
    tables = generate_dataset(n_loans=n_loans, seed=seed)
    for name, df in tables.items():
        df.to_csv(raw_dir / f"{name}.csv", index=False)

    print("[2/6] Building SQLite database and KPI views...")
    build_database(db_path=db_path, tables=tables, sql_dir=sql_dir)

    monthly_kpis = query_df(db_path, "SELECT * FROM v_portfolio_monthly_kpis")
    bucket_kpis = query_df(db_path, "SELECT * FROM v_bucket_funnel_kpis")
    channel_kpis = query_df(db_path, "SELECT * FROM v_channel_kpis")
    roll_rates = query_file_df(db_path, sql_dir / "03_roll_rates.sql")
    ab_sql_summary = query_file_df(db_path, sql_dir / "04_ab_test_analysis.sql")
    exp_df = query_df(db_path, "SELECT * FROM v_experiment_account_level")

    monthly_kpis.to_csv(results_dir / "portfolio_monthly_kpis.csv", index=False)
    bucket_kpis.to_csv(results_dir / "bucket_funnel_kpis.csv", index=False)
    channel_kpis.to_csv(results_dir / "channel_kpis.csv", index=False)
    roll_rates.to_csv(results_dir / "roll_rates.csv", index=False)
    ab_sql_summary.to_csv(results_dir / "ab_test_sql_summary.csv", index=False)

    print("[3/6] Running statistical A/B test & segment heterogeneity analysis...")
    ab_summary, seg_df = analyze_experiment(exp_df)
    (results_dir / "ab_test_summary.json").write_text(json.dumps(ab_summary, indent=2), encoding="utf-8")
    seg_df.to_csv(results_dir / "ab_test_segments.csv", index=False)

    print("[4/6] Training leakage-free baseline self-cure models (time split)...")
    features_df = query_file_df(db_path, sql_dir / "05_ml_features.sql")
    model_summary, deciles_df, plot_data = train_and_evaluate_self_cure_models(features_df)
    (results_dir / "self_cure_model_summary.json").write_text(
        json.dumps(model_summary, indent=2), encoding="utf-8"
    )
    deciles_df.to_csv(results_dir / "self_cure_decile_lift.csv", index=False)

    print("[5/6] Rendering charts...")
    plot_portfolio_roll_rates(monthly_kpis, roll_rates, images_dir / "portfolio_roll_rates.png")
    plot_ab_test_funnel_ci(ab_summary, images_dir / "ab_test_funnel_ci.png")
    plot_ab_test_segments(seg_df, ab_summary, images_dir / "ab_test_segments.png")
    plot_self_cure_model_eval(model_summary, deciles_df, plot_data, images_dir / "self_cure_model_eval.png")

    print("[6/6] Rendering REPORT.html...")
    render_report_html(
        ab_summary=ab_summary,
        seg_df=seg_df,
        monthly_kpis=monthly_kpis,
        model_summary=model_summary,
        deciles_df=deciles_df,
        out_path=project_root / "REPORT.html",
    )

    cure = ab_summary["binary_metrics"]["cure_rate"]
    print(
        f"Done! Experiment n={ab_summary['srm']['total']:,} | "
        f"Cure: {cure['rate_control']*100:.2f}% -> {cure['rate_treatment']*100:.2f}% "
        f"({cure['abs_lift']*100:+.2f} pp, p={cure['p_value_z']:.4f}) | "
        f"Model winner: {model_summary['winner']} "
        f"(PR-AUC={model_summary['models'][model_summary['winner']]['pr_auc']:.4f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collections A/B Test & Portfolio Analytics CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run-all", help="Generate data, run SQL, stats, ML, charts, and report.")
    run_p.add_argument("--n-loans", type=int, default=30_000)
    run_p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.command == "run-all":
        run_all(n_loans=args.n_loans, seed=args.seed)


if __name__ == "__main__":
    main()
