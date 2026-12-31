"""SQLite database builder and SQL query runner."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def build_database(
    db_path: Path,
    tables: dict[str, pd.DataFrame],
    sql_dir: Path,
) -> None:
    """Create schema, load tables in FK order, and register reusable KPI views."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        conn.executescript((sql_dir / "01_schema.sql").read_text(encoding="utf-8"))
        for table_name in ("loans", "loan_cycles", "experiment_assignments", "collection_outcomes"):
            tables[table_name].to_sql(table_name, conn, if_exists="append", index=False)
        conn.executescript((sql_dir / "02_kpi_views.sql").read_text(encoding="utf-8"))
        conn.commit()


def query_df(db_path: Path, sql: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def query_file_df(db_path: Path, sql_file: Path) -> pd.DataFrame:
    return query_df(db_path, sql_file.read_text(encoding="utf-8"))
