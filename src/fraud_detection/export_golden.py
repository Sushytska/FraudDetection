"""Export a golden file for .NET parity tests (raw input -> features -> probability)."""

import hashlib
import json
from datetime import UTC, datetime

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from fraud_detection import config
from fraud_detection.data import load_raw, time_split, to_xy

MODELS = config.PROJECT_ROOT / "models"
OUT = config.PROJECT_ROOT / "tests" / "fixtures" / "golden.json"
SEED = 42


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    pipe = joblib.load(MODELS / "model.joblib")
    meta = json.loads((MODELS / "metadata.json").read_text())
    thr = meta["threshold"]
    raw_cols = meta["raw_input_columns"]

    _, _, test = time_split(load_raw())
    X_te, y_te = to_xy(test)
    X_te = X_te.reset_index(drop=True)
    y = np.asarray(y_te)

    # the same three calculations as in session 1
    feats = pipe[:-1].transform(X_te)
    assert list(feats.columns) == config.MODEL_FEATURES
    p_ref = pipe.predict_proba(X_te)[:, 1]
    sess = ort.InferenceSession(str(MODELS / "model.onnx"), providers=["CPUExecutionProvider"])
    p_onnx = sess.run(["probabilities"], {"input": feats.to_numpy(np.float32)})[0][:, 1]

    # stratified selection
    rng = np.random.default_rng(SEED)

    def pick(mask, n, case):
        idx = np.flatnonzero(mask)
        if len(idx) > n:
            idx = rng.choice(idx, n, replace=False)
        return pd.DataFrame({"i": idx, "case": case})

    step = X_te["step"].to_numpy()
    sel = (
        pd.concat(
            [
                pick(y == 1, 200, "fraud"),
                pick(y == 0, 300, "legit"),
                pick(np.abs(p_ref - thr) < 0.05, 100, "near_threshold"),
                pick(p_ref >= 0.999999, 50, "saturated"),
                pick(X_te["oldbalanceOrg"].to_numpy() == 0, 50, "zero_balance"),
                pick(X_te["type"].astype(str).to_numpy() == "TRANSFER", 50, "transfer"),
                pick(np.isin(step % 24, [0, 23]), 50, "hour_edge"),
            ]
        )
        .drop_duplicates("i")
        .sort_values("i")
    )

    # to_dict("records") converts numpy types to plain int/float/str that json can write
    inputs = X_te[raw_cols].to_dict("records")
    feat_rows = feats.to_dict("records")

    rows = [
        {
            "id": int(i),
            "case": case,
            "label": int(y[i]),
            "input": {**inputs[i], "type": str(inputs[i]["type"])},
            "features": feat_rows[i],
            "p_ref": float(p_ref[i]),
            "p_onnx": float(p_onnx[i]),
            "is_fraud": bool(p_ref[i] >= thr),  # same operator as api.py
        }
        for i, case in zip(sel["i"], sel["case"], strict=False)
    ]

    # sanity checks before writing
    print(sel["case"].value_counts().to_string())
    assert {r["input"]["type"] for r in rows} == {"TRANSFER", "CASH_OUT"}
    assert 0 < sum(r["is_fraud"] for r in rows) < len(rows)
    print("max |p_ref - p_onnx| in golden:", max(abs(r["p_ref"] - r["p_onnx"]) for r in rows))

    golden = {
        "meta": {
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "threshold": thr,
            "model_features": config.MODEL_FEATURES,  # order = ONNX input contract
            "onnx_sha256": sha256(MODELS / "model.onnx"),
            "joblib_sha256": sha256(MODELS / "model.joblib"),
            "rows": len(rows),
        },
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(golden, indent=1))
    print(f"wrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
