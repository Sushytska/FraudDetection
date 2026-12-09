"""Regression tests: the current model must reproduce predictions saved in golden.json."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection import config

GOLDEN = config.PROJECT_ROOT / "tests" / "fixtures" / "golden.json"
REGENERATE = "golden.json is stale: run python -m fraud_detection.export_golden"

pytestmark = pytest.mark.skipif(
    not (config.MODEL_PATH).exists(), reason="model not trained yet"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bad_ids(golden, bad):
    """First 10 row ids that failed: helps to find them in the notebook."""
    return [r["id"] for r, b in zip(golden["rows"], bad, strict=False) if b][:10]


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text())


@pytest.fixture(scope="module")
def meta():
    return json.loads((config.MODELS_DIR / "metadata.json").read_text())


@pytest.fixture(scope="module")
def pipe():
    return joblib.load(config.MODEL_PATH)


@pytest.fixture(scope="module")
def X(golden, meta):
    # the same way api.py builds the input: raw fields in the contract order
    return pd.DataFrame([r["input"] for r in golden["rows"]], columns=meta["raw_input_columns"])


@pytest.fixture(scope="module")
def p_now(pipe, X):
    return pipe.predict_proba(X)[:, 1]


def test_golden_is_for_current_model(golden):
    assert golden["meta"]["joblib_sha256"] == sha256(config.MODEL_PATH), REGENERATE


def test_threshold_unchanged(golden, meta):
    assert meta["threshold"] == golden["meta"]["threshold"], REGENERATE


def test_features_match(golden, pipe, X):
    expected = pd.DataFrame([r["features"] for r in golden["rows"]])[config.MODEL_FEATURES]
    actual = pipe[:-1].transform(X).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=True)


def test_probabilities_match(golden, p_now):
    expected = np.array([r["p_ref"] for r in golden["rows"]])
    bad = ~np.isclose(p_now, expected, rtol=1e-9, atol=1e-12)
    assert not bad.any(), (
        f"{bad.sum()} rows differ, e.g. ids {bad_ids(golden, bad)}; "
        f"max |diff| = {np.abs(p_now - expected).max():.3e}"
    )


def test_decisions_match(golden, meta, p_now):
    expected = np.array([r["is_fraud"] for r in golden["rows"]])
    bad = (p_now >= meta["threshold"]) != expected  # same operator as api.py
    assert not bad.any(), f"{bad.sum()} decisions changed, ids {bad_ids(golden, bad)}"


def test_onnx_matches(golden):
    ort = pytest.importorskip("onnxruntime")  # dev-only dependency
    path = config.MODELS_DIR / "model.onnx"
    if not path.exists():
        pytest.skip("model.onnx not exported")
    assert golden["meta"]["onnx_sha256"] == sha256(path), REGENERATE

    feats = np.array(
        [[r["features"][c] for c in config.MODEL_FEATURES] for r in golden["rows"]],
        dtype=np.float32,
    )
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = sess.run(["probabilities"], {"input": feats})[0][:, 1].astype(np.float64)
    expected = np.array([r["p_onnx"] for r in golden["rows"]])
    bad = ~np.isclose(actual, expected, rtol=1e-6, atol=1e-12)
    assert not bad.any(), f"{bad.sum()} rows differ, ids {bad_ids(golden, bad)}"
