from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
DELIVERABLES_DIR = ROOT_DIR / "deliverables"
SQL_DIR = ROOT_DIR / "sql"

DB_PATH = WAREHOUSE_DIR / "finopsflow.duckdb"
AUDIT_PATH = WAREHOUSE_DIR / "data_quality_audit.json"
EVAL_JSON_PATH = WAREHOUSE_DIR / "model_evaluation_metrics.json"

FX_RATES_TO_USD = {
    "USD": 1.0,
    "EUR": 1.08,
    "INR": 0.012,
}

DEFAULT_MONTHLY_BUDGET_USD = 52000.0
IDLE_CPU_THRESHOLD_PCT = 15.0
RIGHTSIZE_SAVINGS_FACTOR = 0.40
COMMITMENT_SAVINGS_FACTOR = 0.28
UNPROFITABLE_COGS_RATIO = 0.70

RANDOM_SEED = 42
SIMULATION_DAYS = 180
START_DATE = "2026-07-01"
