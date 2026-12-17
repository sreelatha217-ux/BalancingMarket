"""
FlexTrader Flexibility forecast

Author: Sreelatha Aihloor Subramanyam
Project: FlexTrader
"""

from pathlib import Path

# =============================================================================
# ENERGY DATA SERVICE
# =============================================================================

PRICE_AREA = "DK1"

IMBALANCE_URL = "https://api.energidataservice.dk/dataset/ImbalancePrice"

GENERATION_URL = "https://api.energidataservice.dk/dataset/GenerationProdTypeExchange"

# Optional future datasets
DAYAHEAD_URL = "https://api.energidataservice.dk/dataset/DayAheadPrices"

FORECAST_URL = "https://api.energidataservice.dk/dataset/Forecasts_5Min"

# =============================================================================
# TIME SETTINGS
# =============================================================================

TIMEZONE_DK = "Europe/Copenhagen"

FREQ = "15min"
#python -c "import pandas as pd, config; df = pd.read_csv(config.FACTORY_DATA_CSV); print(df.columns.tolist()); print(df.head())"

PREDICTION_LENGTH = 4          # 4 × 15 minutes = next hour

YEARS_BACK = 1                 # Historical data to download

# =============================================================================
# XGBOOST SETTINGS
# =============================================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

VALIDATION_SIZE = 0.20

N_ESTIMATORS = 300

MAX_DEPTH = 5

LEARNING_RATE = 0.03

SUBSAMPLE = 0.80

COLSAMPLE_BYTREE = 0.75

MIN_CHILD_WEIGHT = 3

GAMMA = 0.10

OBJECTIVE_CLASSIFICATION = "multi:softprob"

OBJECTIVE_REGRESSION = "reg:squarederror"

# =============================================================================
# DIRECTION CLASSES
# =============================================================================

DIRECTION_MAPPING = {
    "Down": 0,
    "No direction": 1,
    "Up": 2
}

CLASS_NAMES = {
    0: "DOWN REGULATION",
    1: "NO ACTION",
    2: "UP REGULATION"
}

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

LAGS = [1, 2, 3, 4]

ROLLING_WINDOWS = [4, 8, 16]

USE_TIME_FEATURES = True

USE_LAG_FEATURES = True

USE_ROLLING_FEATURES = True

USE_CYCLICAL_TIME = True

# =============================================================================
# TARGETS
# =============================================================================

TARGET_DIRECTION = "DominatingDirection"

TARGET_UP_PRICE = "mFRRMarginalPriceUpEUR"

TARGET_DOWN_PRICE = "mFRRMarginalPriceDownEUR"

# =============================================================================
# FACTORY FLEXIBILITY SETTINGS
# =============================================================================

BATTERY_EFFICIENCY = 0.95

BATTERY_MAX_POWER_MW = 5.0

BATTERY_CAPACITY_MWH = 20.0

FLEXIBILITY_THRESHOLD = 0.70

# =============================================================================
# SCHEDULER
# =============================================================================

SCHEDULE_MINUTES = [10, 25, 40, 55]

# =============================================================================
# PROJECT DIRECTORIES
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# =============================================================================
# RAW DATA
# =============================================================================

IMBALANCE_RAW_CSV = DATA_DIR / "imbalance_raw.csv"

GENERATION_RAW_CSV = DATA_DIR / "generation_raw.csv"

# =============================================================================
# MERGED DATASETS
# =============================================================================

MERGED_DATASET_CSV = DATA_DIR / "merged_training_dataset.csv"

FEATURE_DATASET_CSV = DATA_DIR / "feature_dataset.csv"

# =============================================================================
# MODELS
# =============================================================================

DIRECTION_MODEL = MODEL_DIR / "direction_xgboost.pkl"

UP_PRICE_MODEL = MODEL_DIR / "up_price_xgboost.pkl"

DOWN_PRICE_MODEL = MODEL_DIR / "down_price_xgboost.pkl"

# =============================================================================
# FORECAST OUTPUTS
# =============================================================================

LATEST_DIRECTION_CSV = REPORT_DIR / "latest_direction_forecast.csv"

LATEST_UP_PRICE_CSV = REPORT_DIR / "latest_up_price_forecast.csv"

LATEST_DOWN_PRICE_CSV = REPORT_DIR / "latest_down_price_forecast.csv"

LATEST_DECISION_CSV = REPORT_DIR / "latest_flexibility_decision.csv"

LATEST_REPORT_XLSX = REPORT_DIR / "latest_report.xlsx"

LATEST_METADATA_JSON = REPORT_DIR / "metadata.json"

# =============================================================================
# FACTORY DATA
# =============================================================================

FACTORY_DATA_CSV = DATA_DIR / "factory_assets.csv"

# =============================================================================
# CORRELATION
# =============================================================================

CORRELATION_MATRIX_CSV = REPORT_DIR / "correlation_matrix.csv"

FEATURE_IMPORTANCE_CSV = REPORT_DIR / "feature_importance.csv"

SHAP_VALUES_CSV = REPORT_DIR / "shap_values.csv"

# =============================================================================
# LEAKAGE PREVENTION & FEATURE EXCLUSION
# =============================================================================

SYSTEM_EXCLUDED_COLS = [
    # Metadata & Time Identifiers
    "timestamp_utc",
    "timestamp_DK",
    "TimeDK",
    "Version",
    # Targets & Settlement outcomes at time t
    "DominatingDirection",
    "mFRRMarginalPriceUpEUR",
    "mFRRMarginalPriceDownEUR",
    "ImbalancePriceEUR",
    "SatisfiedDemand",
    "aFRRUp",
    "aFRRDown",
    # Real-time unlagged grid actuals at time t (Use forecasts & lag features instead!)
    "GrossCon",
    "OffshoreWindPower",
    "OnshoreWindPower",
    "HydroPower",
    "SolarPower",
    "SolarPowerSelfCon",
    "Biomass",
    "Biogas",
    "Waste",
    "FossilGas",
    "FossilOil",
    "FossilHardCoal",
    "ExchangeGreatBelt",
    "ExchangeGermany",
    "ExchangeSweden",
    "ExchangeNorway",
    "ExchangeNetherlands",
    "ExchangeGreatBritain",
    "CO2PerkWh",
    "ProductionLt100MW",
    "ProductionGe100MW",
    "Wind",
    "Solar",
    "CHP",
    "Thermal",
    "Imports",
    "Exports",
]