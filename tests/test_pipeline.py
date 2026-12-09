import numpy as np
import pandas as pd
import pytest
from pandas import DataFrame

from fraud_detection.features import make_features
from fraud_detection.pipeline import build_pipeline


@pytest.fixture
def raw_df():
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "step": rng.integers(1, 744, n),
            "type": rng.choice(["TRANSFER", "CASH_OUT"], n),
            "amount": rng.uniform(1, 1e6, n),
            "oldbalanceOrg": rng.uniform(0, 1e6, n),
            "oldbalanceDest": rng.uniform(0, 1e6, n),
        }
    )


def test_make_features_adds_columns_and_does_not_mutate(raw_df: DataFrame):
    before = raw_df.copy()
    out = make_features(raw_df)
    assert "is_transfer" in out.columns
    assert "hour" in out.columns
    assert "amount_to_balance" in out.columns
    pd.testing.assert_frame_equal(raw_df, before)
    assert out["hour"].between(0, 23).all()


def test_pipeline_fit_predict(raw_df: DataFrame):
    y = np.r_[np.ones(20), np.zeros(180)].astype(int)  # 20 frauds, 180 non-frauds
    pipe = build_pipeline({"n_estimators": 10})  # small number of trees for speed
    pipe.fit(raw_df, y)
    proba = pipe.predict_proba(raw_df)
    assert proba.shape == (200, 2)
    assert proba.min() >= 0
    assert proba.max() <= 1
