"""Central configuration for the Credit Card Fraud Detection project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "dataset" / "creditcard.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model_pipeline.joblib"
METRICS_JSON_PATH = ARTIFACTS_DIR / "model_comparison.json"
METRICS_CSV_PATH = ARTIFACTS_DIR / "model_comparison.csv"
SAMPLE_TEST_PATH = ARTIFACTS_DIR / "sample_test_cases.csv"
HISTORY_CSV_PATH = ARTIFACTS_DIR / "prediction_history.csv"
HISTORY_DB_PATH = ARTIFACTS_DIR / "prediction_history.db"
DISPLAY_HISTORY_LIMIT = 25

TARGET_COL = "Class"
SCALED_FEATURES = ["Time", "Amount"]
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURE_COLS = ["Time", *PCA_FEATURES, "Amount"]

RANDOM_STATE = 42
TEST_SIZE = 0.20
