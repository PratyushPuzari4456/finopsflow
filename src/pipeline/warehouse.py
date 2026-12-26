from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.config import AUDIT_PATH, DB_PATH, RAW_DIR, SQL_DIR
from src.pipeline.validator import run_stage1_pipeline


def _run_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> None:
    con.execute(sql_path.read_text(encoding="utf-8"))


def load_tables_to_duckdb(
    tables: dict[str, pd.DataFrame],
    db_path: Path = DB_PATH,
    sql_dir: Path = SQL_DIR,
) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        for name, df in tables.items():
            con.register("_tmp_df", df)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_df")
            con.unregister("_tmp_df")

        for sql_file in sorted(sql_dir.glob("*.sql")):
            _run_sql_file(con, sql_file)
    finally:
        con.close()
    return db_path


def build_warehouse(
    db_path: Path = DB_PATH,
    raw_dir: Path = RAW_DIR,
    audit_path: Path = AUDIT_PATH,
    sql_dir: Path = SQL_DIR,
    allocation_mode: str = "telemetry",
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    from src.pipeline.allocator import allocate_cloud_costs

    cleaned, audit = run_stage1_pipeline(raw_dir=raw_dir, audit_path=audit_path)
    mart_ue = allocate_cloud_costs(
        costs=cleaned["fact_cloud_costs_focus"],
        telemetry=cleaned["fact_product_telemetry"],
        revenue=cleaned["fact_revenue_daily"],
        features=cleaned["dim_features"],
        mode=allocation_mode,
    )
    all_tables = {**cleaned, "mart_unit_economics": mart_ue}
    load_tables_to_duckdb(all_tables, db_path=db_path, sql_dir=sql_dir)
    return all_tables, audit


def query_df(sql: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute(sql).df()
    finally:
        con.close()
