import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection import config
from fraud_detection.api import app
from fraud_detection.schemas import Transaction

pytestmark = pytest.mark.skipif(
    not (config.MODEL_PATH).exists(),
    reason="first run `python -m fraud_detection.train` to create model.joblib and metadata.json",
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # Without `with`, the lifespan events won't be triggered,
        # so state["pipe"] and state["meta"] will be empty
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_probability(client):
    tx = Transaction(
        step=502, type="TRANSFER", amount=158366.75, oldbalanceOrg=42713.0, oldbalanceDest=0.0
    )
    response = client.post("/predict", json=tx.model_dump())
    assert response.status_code == 200
    result = response.json()
    assert 0 <= result["probability"] <= 1
    assert isinstance(result["is_fraud"], bool)


def test_unknown_type_rejected(client):
    body = {
        "step": 1,
        "type": "UNKNOWN_TYPE",
        "amount": 1000.0,
        "oldbalanceOrg": 5000.0,
        "oldbalanceDest": 2000.0,
    }
    response = client.post("/predict", json=body)
    assert response.status_code == 422  # Unprocessable Entity


def test_schema_matches_metadata():
    meta = json.loads((config.MODELS_DIR / "metadata.json").read_text())
    assert set(Transaction.model_fields) == set(meta["raw_input_columns"])


def test_parity_with_pipeline(client):
    body = {
        "step": 502,
        "type": "TRANSFER",
        "amount": 158366.75,
        "oldbalanceOrg": 42713.0,
        "oldbalanceDest": 0.0,
    }
    pipe = joblib.load(config.MODEL_PATH)
    meta = json.loads((config.MODELS_DIR / "metadata.json").read_text())
    X = pd.DataFrame([body], columns=meta["raw_input_columns"])
    expected = pipe.predict_proba(X)[0, 1]
    got = client.post("/predict", json=body).json()["probability"]
    assert got == pytest.approx(expected, rel=1e-9)
