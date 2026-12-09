from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "paysim_tc.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"

MLFLOW_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACTS = (PROJECT_ROOT / "mlruns").as_uri()
EXPERIMENT = "fraud-paysim"
SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    "fraud_detection.features.make_features",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
]

TARGET = "isFraud"
SPLIT_STEP = 500
VAL_QUANTILE = 0.8
COST_FP = 5

# reg_lambda=1.0 is required: without it PR-AUC on test drops 0.9997 → 0.304 (see 04_lgbm_threshold)
LGBM_PARAMS = {"reg_lambda": 1.0, "max_bin": 4095, "random_state": 42, "verbose": -1}

RAW_INPUT_COLUMNS = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]

MODEL_FEATURES = [
    "amount",
    "is_transfer",
    "hour",
    "oldbalanceOrg",
    "oldbalanceDest",
    "amount_to_balance",
]

EXCLUDED = {
    "newbalanceOrig": "balance after transaction → leakage",
    "newbalanceDest": "balance after transaction → leakage",
    "nameOrig": "ID, millions of unique values",
    "nameDest": "ID, millions of unique values",
}
