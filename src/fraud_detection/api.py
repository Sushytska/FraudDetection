import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from fraud_detection import config
from fraud_detection.schemas import Prediction, Transaction

MODEL_DIR = Path(os.getenv("MODEL_DIR", config.MODELS_DIR))
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["pipe"] = joblib.load(MODEL_DIR / "model.joblib")
    state["meta"] = json.loads((MODEL_DIR / "metadata.json").read_text())
    yield
    state.clear()


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


@app.get("/health")
def health():
    if "pipe" not in state:
        raise HTTPException(status_code=503, detail="model not loaded")
    meta = state["meta"]
    return {
        "status": "ok",
        "threshold": round(meta["threshold"], 4),
        "trained_at": meta["trained_at"],
    }


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction) -> Prediction:
    meta = state["meta"]
    X = pd.DataFrame([tx.model_dump()], columns=meta["raw_input_columns"])
    proba = state["pipe"].predict_proba(X)[0, 1]
    return Prediction(probability=proba, is_fraud=proba >= meta["threshold"])
