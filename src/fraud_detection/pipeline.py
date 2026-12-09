from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from fraud_detection import config
from fraud_detection.features import make_features


def build_pipeline(params: dict | None = None) -> Pipeline:
    lgbm_params = {**config.LGBM_PARAMS, **(params or {})}

    select = ColumnTransformer(
        [("num", "passthrough", config.MODEL_FEATURES)],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipe = Pipeline(
        [
            ("features", FunctionTransformer(make_features)),
            ("select", select),
            ("model", LGBMClassifier(**lgbm_params)),
        ]
    )
    return pipe.set_output(transform="pandas")
