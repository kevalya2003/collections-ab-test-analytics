"""Parity checks ensuring SQL queries and independent pandas calculations match."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate_dataset
from collections_analytics.ab_test import analyze_experiment
from collections_analytics.db import build_database, query_df, query_file_df

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"


@pytest.fixture(scope="module")
def built_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, pd.DataFrame]]:
    db_path = tmp_path_factory.mktemp("sql_parity") / "collections.db"
    tables = generate_dataset(n_loans=6_000, seed=42)
    build_database(db_path=db_path, tables=tables, sql_dir=SQL_DIR)
    return db_path, tables


def test_roll_rate_rows_sum_to_one(built_db: tuple[Path, dict[str, pd.DataFrame]]) -> None:
    db_path, _ = built_db
    roll = query_file_df(db_path, SQL_DIR / "03_roll_rates.sql")
    row_sums = roll.groupby("from_bucket")["transition_rate"].sum()
    assert len(row_sums) == 5
    for bucket, total in row_sums.items():
        assert np.isclose(total, 1.0, atol=1e-9), f"{bucket} row sum != 1.0 ({total})"


def test_ab_test_sql_matches_python_exactly(built_db: tuple[Path, dict[str, pd.DataFrame]]) -> None:
    db_path, _ = built_db
    sql_sum = query_file_df(db_path, SQL_DIR / "04_ab_test_analysis.sql").set_index("variant")
    exp_df = query_df(db_path, "SELECT * FROM v_experiment_account_level")
    py_sum, _ = analyze_experiment(exp_df)

    # Counts
    assert int(sql_sum.loc["control_human", "n_loans"]) == py_sum["srm"]["n_control"]
    assert int(sql_sum.loc["treatment_voice_ai", "n_loans"]) == py_sum["srm"]["n_treatment"]

    # Funnel rates (SQL rounds to 6 decimals)
    for key, col in [
        ("cure_rate", "cure_rate"),
        ("contactability_rate", "contactability_rate"),
        ("rpc_given_contact", "rpc_given_contact"),
        ("ptp_given_rpc", "ptp_given_rpc"),
        ("kept_ptp_rate", "kept_ptp_rate"),
    ]:
        assert np.isclose(
            sql_sum.loc["control_human", col],
            py_sum["binary_metrics"][key]["rate_control"],
            atol=1e-6,
        ), f"Control mismatch on {key}"
        assert np.isclose(
            sql_sum.loc["treatment_voice_ai", col],
            py_sum["binary_metrics"][key]["rate_treatment"],
            atol=1e-6,
        ), f"Treatment mismatch on {key}"

    # Weighted recovery rate & cost per cure
    assert np.isclose(
        sql_sum.loc["control_human", "weighted_recovery_rate"],
        py_sum["economics"]["weighted_recovery_rate_control"],
        atol=1e-6,
    )
    assert np.isclose(
        sql_sum.loc["treatment_voice_ai", "weighted_recovery_rate"],
        py_sum["economics"]["weighted_recovery_rate_treatment"],
        atol=1e-6,
    )
    assert np.isclose(
        sql_sum.loc["control_human", "cost_per_cure_inr"],
        py_sum["economics"]["cost_per_cure_control_inr"],
        atol=1e-2,
    )
    assert np.isclose(
        sql_sum.loc["treatment_voice_ai", "cost_per_cure_inr"],
        py_sum["economics"]["cost_per_cure_treatment_inr"],
        atol=1e-2,
    )


def test_monthly_kpi_recovery_denominator_parity(built_db: tuple[Path, dict[str, pd.DataFrame]]) -> None:
    db_path, tables = built_db
    sql_m = query_df(db_path, "SELECT * FROM v_portfolio_monthly_kpis")
    lc = tables["loan_cycles"]
    for _, row in sql_m.iterrows():
        sub = lc[(lc["cycle_id"] == row["cycle_id"]) & (lc["start_dpd_bucket"] != "0 (Current)")]
        expected_rec = sub["amount_paid_inr"].sum() / sub["overdue_amount_inr"].sum()
        expected_cure = sub["cured_in_cycle"].mean()
        assert np.isclose(row["recovery_rate"], expected_rec, atol=1e-6)
        assert np.isclose(row["cure_rate"], expected_cure, atol=1e-6)
