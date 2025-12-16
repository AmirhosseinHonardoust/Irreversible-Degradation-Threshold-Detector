from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_RAW = BASE_DIR / "data" / "raw" / "laptop_battery_health_usage.csv"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR = BASE_DIR / "reports"
REPORTS_METRICS_DIR = REPORTS_DIR / "metrics"
REPORTS_FIGURES_DIR = REPORTS_DIR / "figures"

# Column names as in the CSV
COL_DEVICE_ID = "device_id"
COL_BRAND = "brand"
COL_MODEL_YEAR = "model_year"
COL_OS = "os"
COL_USAGE_TYPE = "usage_type"
COL_DAILY_USAGE = "daily_usage_hours"
COL_CYCLES = "charging_cycles"
COL_CHARGE_LIMIT = "avg_charge_limit_percent"
COL_HEALTH = "battery_health_percent"
COL_AGE_MONTHS = "battery_age_months"
COL_OVERHEAT = "overheating_issues"
COL_PERF = "performance_rating"

# Engineered columns
COL_CYCLES_N = "cycles_norm"
COL_USAGE_N = "usage_norm"
COL_AGE_N = "age_norm"
COL_CHARGELIMIT_N = "charge_limit_norm"
COL_HEALTH_N = "health_norm"
COL_OVERHEAT_FLAG = "overheat_flag"

COL_STRESS_INDEX = "stress_index"
COL_BUFFER_INDEX = "buffer_index"
COL_DEGRADATION_INTENSITY = "degradation_intensity"

COL_REGIME_ID = "regime_id"
COL_REGIME_LABEL = "regime_label"
COL_THRESHOLD_SCORE = "threshold_score"

# Pseudo-label for irreversible regime (for DecisionTree)
COL_IRREVERSIBLE_LABEL = "irreversible_label"

# Model path
TREE_MODEL_PATH = MODELS_DIR / "irreversible_tree.joblib"

# Features used for supervised threshold model
SUPERVISED_FEATURES = [
    COL_DAILY_USAGE,
    COL_CYCLES,
    COL_CHARGE_LIMIT,
    COL_AGE_MONTHS,
    COL_PERF,
    COL_OVERHEAT_FLAG,
]
