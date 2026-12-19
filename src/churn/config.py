"""Single source of truth for paths, feature definitions and thresholds.

Everything that more than one module needs (feature lists, allowed categories,
numeric bounds, promotion criteria) lives here so it is never duplicated.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------- data
DATA_PATH = Path(os.getenv("CHURN_DATA_PATH", ROOT / "data" / "Customer-Churn-Records.csv"))
TARGET = "Exited"

NUMERIC_FEATURES = [
    "Age",
    "CreditScore",
    "Tenure",
    "Balance",
    "EstimatedSalary",
    "NumOfProducts",
]
BINARY_FEATURES = ["HasCrCard", "IsActiveMember"]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES  # the 10 inputs

CATEGORIES = {
    "Geography": ("France", "Germany", "Spain"),
    "Gender": ("Female", "Male"),
}
# (min, max) inclusive; None = unbounded. Wider than the training range on purpose
# so legitimate new customers are accepted; drift monitoring watches the shift.
NUMERIC_BOUNDS = {
    "Age": (18, 100),
    "CreditScore": (300, 850),
    "Tenure": (0, 60),
    "Balance": (0, None),
    "EstimatedSalary": (0, None),
    "NumOfProducts": (1, 10),
}

# Columns deliberately NOT used, with the reason (documented in MODEL_CARD.md).
EXCLUDED_COLUMNS = {
    "RowNumber": "identifier",
    "CustomerId": "identifier",
    "Surname": "identifier / personal data",
    "Complain": "target leakage (0.996 correlation with Exited)",
    "Satisfaction Score": "recorded after a complaint; tied to the leaking Complain field",
    "Card Type": "not part of the agreed ten input features",
    "Point Earned": "not part of the agreed ten input features",
}

# ---------------------------------------------------------------- modelling
RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
THRESHOLD_GRID_START, THRESHOLD_GRID_STOP, THRESHOLD_GRID_STEP = 0.05, 0.90, 0.01
CANDIDATE_THRESHOLD_NOTE = 0.25  # the value found in earlier notebook experiments

# ---------------------------------------------------------------- MLflow
MLFLOW_DIR = Path(os.getenv("CHURN_MLFLOW_DIR", ROOT / "mlflow"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}")
MLFLOW_ARTIFACT_ROOT = os.getenv("CHURN_MLFLOW_ARTIFACTS", (MLFLOW_DIR / "artifacts").as_uri())
EXPERIMENT_NAME = os.getenv("CHURN_EXPERIMENT", "Bank-Customer-Churn")
REGISTERED_MODEL_NAME = os.getenv("CHURN_MODEL_NAME", "ChurnModel")
ALIAS_CANDIDATE = "candidate"
ALIAS_CHAMPION = "champion"

# ---------------------------------------------------------------- serving
MODEL_DIR = Path(os.getenv("CHURN_MODEL_DIR", ROOT / "models" / "champion"))
API_LOG_PATH = Path(os.getenv("CHURN_API_LOG", ROOT / "logs" / "api_requests.jsonl"))
MAX_BATCH_SIZE = int(os.getenv("CHURN_MAX_BATCH", "1000"))

# ---------------------------------------------------------------- promotion gates
# Evaluated on cross-validation / out-of-fold results from the TRAINING split only.
# The test split is never used to approve a model.
PROMOTION_MIN_CV_ROC_AUC = 0.74
PROMOTION_MIN_CV_AVERAGE_PRECISION = 0.44
PROMOTION_MIN_OOF_RECALL = 0.50
PROMOTION_MIN_OOF_PRECISION = 0.35
PROMOTION_MAX_AP_REGRESSION = 0.005  # candidate may be at most this much worse than champion

# ---------------------------------------------------------------- monitoring thresholds
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_ALPHA = 0.01
CHI2_ALPHA = 0.01
MISSING_ALERT_FRACTION = 0.01

# ---------------------------------------------------------------- monitoring: performance alerts
PERF_ROC_AUC_DROP_ALERT = 0.03  # absolute drop vs reference
PERF_RECALL_DROP_ALERT = 0.10
PERF_PRECISION_DROP_ALERT = 0.10
MIN_ROWS_FOR_DRIFT = 200  # below this, drift statistics are flagged as unreliable
