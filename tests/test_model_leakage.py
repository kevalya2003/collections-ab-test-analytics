"""Tests enforcing point-in-time feature hygiene and baseline model quality."""

from __future__ import annotations

from pathlib import Path

from data.generate_data import generate_dataset
from collections_analytics.db import build_database, query_file_df
from collections_analytics.model import (
    ALL_FEATURES,
    FORBIDDEN_LEAKAGE_COLUMNS,
    TEST_CYCLES,
    TRAIN_CYCLES,
    train_and_evaluate_self_cure_models,
)

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"


def test_no_leakage_columns_and_chronological_split(tmp_path: Path) -> None:
    assert max(TRAIN_CYCLES) < min(TEST_CYCLES)
    assert not (set(ALL_FEATURES) & FORBIDDEN_LEAKAGE_COLUMNS)

    db_path = tmp_path / "ml.db"
    tables = generate_dataset(n_loans=8_000, seed=42)
    build_database(db_path=db_path, tables=tables, sql_dir=SQL_DIR)

    features_df = query_file_df(db_path, SQL_DIR / "05_ml_features.sql")
    # Every row must start at cycle >= 2 so lags are populated
    assert features_df["cycle_id"].min() >= 2
    # Must contain only 1-30 and 31-60 DPD accounts
    assert set(features_df["start_dpd_bucket"].unique()).issubset({"1-30", "31-60"})
    # Verify prior_delinquent_cycles has no nulls
    assert features_df["prior_delinquent_cycles"].notna().all()

    summary, deciles, _ = train_and_evaluate_self_cure_models(features_df)
    base_rate = summary["split"]["test_positive_rate"]

    for name, metrics in summary["models"].items():
        assert metrics["roc_auc"] > 0.65, f"{name} ROC-AUC unexpectedly low: {metrics['roc_auc']}"
        assert metrics["pr_auc"] > base_rate + 0.08, f"{name} PR-AUC failed to beat base rate"
        assert metrics["precision_at_20pct"] > base_rate

    # Top decile should outperform bottom decile meaningfully
    assert deciles.loc[deciles["decile"] == 1, "actual_cure_rate"].iloc[0] > deciles.loc[
        deciles["decile"] == 10, "actual_cure_rate"
    ].iloc[0]
