# Fraud Detection API

![CI](https://github.com/Sushytska/FraudDetection/actions/workflows/ci.yml/badge.svg)


# Fraud Detection (PaySim)

Fraud detection on mobile-money transactions. The model is LightGBM, the decision threshold is chosen by business cost, and the code is a Python package with a training script.
*Planned:* MLflow tracking, a FastAPI `/predict` endpoint in Docker, and ONNX export called from ASP.NET Core.

## Results (test set, never used for any choice)

| Model | PR-AUC | Recall | Alerts | Cost at chosen threshold |
|---|---|---|---|---|
| Do nothing | – | 0 | 0 | 4,040,737,754 |
| Review everything | – | 1 | 124,630 | 609,890 |
| Logistic Regression | 0.5536 | 0.9770 | 106,424 | 30,482,704 |
| **LightGBM** | **0.9997** | 0.9996 | 2,653 | 399,055 |
| LightGBM + `scale_pos_weight` | 0.9257 | 1.0000 | 2,864 | 1,060 |

Cost = amount of missed fraud + 5 per false alarm (the cost of a manual review).

> TODO (session 3): choose between LightGBM and LightGBM + `scale_pos_weight` by **validation** cost, not by this table.

## Data

- [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1): ~6.3M simulated transactions, ~0.13% fraud.
- Only `TRANSFER` and `CASH_OUT` are kept, because fraud occurs only in these types.
- **Split by time, not at random:**

| Split | Steps | Rows | Fraud rate | Used for |
|---|---|---|---|---|
| `tr` | first 80% of steps ≤ 500 | 2,645,779 (tr + va) | 0.18% | training |
| `va` | last 20% of steps ≤ 500 | ↑ | 0.32% | choosing the threshold |
| `test` | steps > 500 | 124,630 | 2.13% | final evaluation, once |

## Features

The model gets 5 raw fields (`step`, `type`, `amount`, `oldbalanceOrg`, `oldbalanceDest`). It builds its own features inside the pipeline: `is_transfer`, `hour = step % 24`, and `amount_to_balance`.

Excluded on purpose:
- `newbalanceOrig`, `newbalanceDest`: balances *after* the transaction, unknown at decision time (leakage);
- `nameOrig`, `nameDest`: IDs with millions of unique values;
- `isFlaggedFraud`: the output of the old rule-based system.

## How to run

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -e ".[dev]"
# put paysim_tc.parquet into data/
python -m fraud_detection.train                          # ~11 s
python -m fraud_detection.train --params '{"scale_pos_weight": 549}'
pytest -v
```

Output in `models/`:
- `model.joblib`: the full sklearn pipeline (features → column selection → LightGBM). It takes raw fields, so training and serving use the same code (no train/serve skew).
- `metadata.json`: threshold, input contract (`raw_input_columns`), feature order, LightGBM parameters, va/test metrics, training time.

## Project structure

```
src/fraud_detection/
├── config.py      # paths, columns, split, cost, LightGBM params
├── data.py        # load_raw, time_split, to_xy
├── features.py    # make_features
├── pipeline.py    # build_pipeline
├── metrics.py     # business_cost, pick_threshold, evaluate
└── train.py       # CLI: python -m fraud_detection.train
notebooks/         # 01–05 research, 06 package check
tests/             # pytest on synthetic data, no real data needed
```

## Findings

- **Why accuracy is useless here:** always predicting "not fraud" already scores 97.87% accuracy on test.
- **What fraud looks like:** almost always a pair. First a TRANSFER of the victim's whole balance to a mule account, then a CASH_OUT of the same amount (`amount_to_balance ≈ 1`). The model catches each leg on its own. Real systems would also link the two legs through the destination account (velocity features).
- **The one missed fraud (399k):** an atypical case. The amount is 3.8% of the balance and the balances did not change. Nothing like it appears in `tr` or `va`, so no threshold chosen on validation could catch it. A rule such as `TRANSFER > 200k` would catch it, which argues for model + rules + monitoring in production.
- **`reg_lambda=1.0` is required:** without it PR-AUC drops to 0.304.

## What I learned

<!-- 5–10 lines in your own words after each session -->
- Week 3, session 1 (pipeline): …
- Week 3, session 2 (train script): …





## MLflow

	        spw549	base
va_cost	    2 938	20 777
va_fn	    2	2
va_fp	    562	12
va PR-AUC	0.75	0.998
test_cost	940	399 055

Both models miss 2 fraud cases on the validation set, but they are different cases. Cost breakdown:

spw: 562 FP × 5 = 2,810, so the missed fraud costs only about 128. spw misses small transactions.
base: 12 FP × 5 = 60, so the missed fraud costs about 20,717. Base misses large amounts.

The decision is sensitive to COST_FP. spw produces ~550 more FPs while saving ~20,590 in FN costs. The break-even point is 20,590 / 550 ≈ 37. If reviewing one alert costs more than ~37 units, base wins. So this choice is correct only under the assumption that COST_FP = 5.

Precision 0.75 on the validation set means that one in every four alerts is a false alarm. This adds to the workload of the team that reviews alerts. The cost accounts for this through COST_FP, but in practice the team also has limited capacity.

PR-AUC is lower (0.75 vs 0.998) because probabilities saturate near 1.0, which hurts ranking but not the decision at the chosen threshold. The choice flips if one false alarm costs more than ~37.

1. MLflow stores the history of all runs, while `metadata.json` describes only the selected model.
2. The model is selected based on business cost on `va`. PR-AUC and the number of errors can be misleading: both models missed two fraud cases, but the amounts involved were different.
3. A signature is the API input contract (it is the same as raw_input_columns). The pipeline accepts raw fields, so there is no train/serve skew.
4. Pickle models are unsafe to load from untrusted sources, so MLflow uses `skops` by default.

## How to run

```bash
python -m fraud_detection.train --run-name lgbm-base
python -m fraud_detection.train --run-name lgbm-spw549 --params '{"scale_pos_weight": 549}' --out models/spw549
# run mlflow ui
mlflow ui --backend-store-uri sqlite:///mlflow.db
```





## Serving: FastAPI

The trained pipeline is served by a FastAPI app (`src/fraud_detection/api.py`).
The model and `metadata.json` are loaded once at startup.

### Run locally

```bash
python -m fraud_detection.train          # creates models/model.joblib + metadata.json
uvicorn fraud_detection.api:app --reload
```

Swagger UI: http://127.0.0.1:8000/docs

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | `200` with model info, `503` if the model is not loaded |
| `POST` | `/predict` | Scores one transaction, returns `{probability, is_fraud}` |

**Request** — the 5 raw fields the model needs. No `newbalance*`, because those
values are only known after the transaction (leakage).

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"step": 502, "type": "TRANSFER", "amount": 158366.75,
       "oldbalanceOrg": 42713.0, "oldbalanceDest": 0.0}'
```

```json
{"probability": 1.397913437815709e-06, "is_fraud": false}
```

`is_fraud = probability >= threshold`. The threshold (≈ 0.84) was chosen on the
validation set by business cost and is read from `metadata.json`, not hardcoded.

### Design decisions

- **No train/serve skew by design.** Feature engineering (`make_features`) lives
  inside the sklearn `Pipeline`. The API sends raw fields and the same code computes
  the features, so the formulas are not duplicated in the service.
- **Strict input contract.** Pydantic schema field names match
  `metadata.json["raw_input_columns"]` (and the MLflow signature).
  `type` is `Literal["TRANSFER", "CASH_OUT"]`, because the model never saw other types:
  `"PAYMENT"` returns `422` and is not silently scored as `CASH_OUT`.
  Negative amounts, missing fields and unknown fields (`extra="forbid"`) are rejected too.
- **Model loaded once** in FastAPI `lifespan` (like a singleton in ASP.NET Core DI).
- **`/predict` is a sync `def`.** Inference is CPU-bound, so FastAPI runs it
  in a thread pool and it does not block the event loop.
- **`MODEL_DIR` env variable** overrides the model location (used in Docker).

### Tests

```bash
pytest -v
```

- `/health` returns 200 with the threshold
- invalid input (unknown `type`, negative `amount`, missing / extra fields) → `422`
- Pydantic schema fields == `raw_input_columns` from `metadata.json`
- **parity test:** API probability == `pipe.predict_proba` on the same row

API tests are skipped (not failed) if `models/model.joblib` does not exist yet.

### What I learned

- Uvicorn is the ASGI server (like Kestrel) and FastAPI is the framework (like ASP.NET Core).
- **Parity check caught a real bug:** my notebook used the base model while the API
  served the `scale_pos_weight=549` model, so the probabilities differed (8.4e-07 vs 1.4e-06).
  After I aligned them, the API and the pipeline matched to the last digit.
  "The API returns a plausible number" does not prove it serves the right model.
- `predict_proba` always returns a numpy array: `[0, 1]` for one transaction,
  `[:, 1]` for a batch. Cast it to `float`/`bool` before returning JSON.
- The comparison operator (`>=`) must be the same in training and serving.
  Even this can create skew at the threshold boundary.







## Docker

The image contains the trained model, so no training is needed to run it.

```bash
docker build -t fraud-api:0.1 .
docker run --rm -p 8000:8000 --name fraud-api fraud-api:0.1
```

Swagger UI: http://localhost:8000/docs

```bash
curl -s http://localhost:8000/health
# {"status":"ok","threshold":0.84,"trained_at":"2026-12-03T11:17:40.131431+00:00"}

curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"step": 501, "type": "TRANSFER", "amount": 705647.68, "oldbalanceOrg": 705647.68, "oldbalanceDest": 0}'
# {"probability":1.0,"is_fraud":true}
```

## Local development

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash); on Linux/macOS: source .venv/bin/activate
pip install -e .

# Training: download PaySim from Kaggle into data/ first
python -m fraud_detection.train    # TODO: check the exact command
mlflow ui                          # compare runs at http://127.0.0.1:5000

uvicorn fraud_detection.api:app --reload
pytest
```

## API

| Method | Path       | Description                                              |
|--------|------------|----------------------------------------------------------|
| GET    | `/health`  | 200 with threshold and training time; 503 if the model is not loaded |
| POST   | `/predict` | Fraud probability and decision for one transaction        |

Request fields match the columns the model was trained on:

| Field            | Type                          | Rule  |
|------------------|-------------------------------|-------|
| `step`           | int                           | ≥ 1   |
| `type`           | `"TRANSFER"` \| `"CASH_OUT"`  | only these two values |
| `amount`         | float                         | ≥ 0   |
| `oldbalanceOrg`  | float                         | ≥ 0   |
| `oldbalanceDest` | float                         | ≥ 0   |

Unknown fields, other transaction types and negative amounts are rejected with 422.

## Design decisions

- **Preprocessing lives inside the pipeline.** One artifact goes from training to serving, which removes train/serve skew. Parity was checked: notebook and API return the same probability for the same rows.
- **Threshold is saved with the model** in `metadata.json`. Retraining with a new threshold does not require code changes.
- **Strict input schema.** `type` is a `Literal["TRANSFER", "CASH_OUT"]` because the model never saw other types; it is better to reject them than to return a plausible but meaningless number. `extra="forbid"` tells clients that fields like `newbalanceOrig` are not used.
- **Model is loaded once at startup** (FastAPI `lifespan`). `/predict` is a sync `def` because inference is CPU-bound; FastAPI runs it in a thread pool so it does not block the event loop.
- **Docker image:**
  - runtime dependencies pinned in `requirements.txt` to the same versions the model was trained with (pickle compatibility); MLflow and dev tools are not in the image;
  - dependencies are installed in their own layer, so code changes rebuild in seconds;
  - the package is installed into the image because the pickled pipeline references `fraud_detection.features` by name;
  - runs as a non-root user, has a `HEALTHCHECK` on `/health`;
  - the model is baked into the image: one image tag = one model version. `MODEL_DIR` can point to another location without code changes.

## Limitations

- PaySim is synthetic data; results do not transfer directly to real payment data.
- Only `TRANSFER` and `CASH_OUT` are supported (fraud in PaySim occurs only in these types).
- Probabilities are not calibrated (values like `1.0` are common with `scale_pos_weight`); use `is_fraud` for decisions, and treat `probability` as a ranking score.
- `model.joblib` is a pickle: load it only from trusted sources.
- No authentication, rate limiting or monitoring; this is a learning project, not production-ready.





## ONNX export
ONNX (Open Neural Network Exchange) is an open file format for trained models. A model is stored not as a Python object, but as a computation graph describing the operations to apply to input numbers to obtain a result. This file can be executed by any language that has an ONNX runtime.

ONNX export verified on the full test set (124,630 rows): max absolute difference in fraud probability vs. the scikit-learn pipeline is 2.8e-6 (float32 vs float64), and no decision changes at threshold 0.84. No test transactions fall within ±0.001 of the threshold, so float32 rounding cannot flip a decision on this data.

The trained model is also exported to [ONNX](https://onnx.ai/) so it can be served from .NET via `Microsoft.ML.OnnxRuntime`, without Python at inference time.

**What goes into ONNX.** Only the LightGBM classifier. Feature engineering (`make_features`) is arbitrary Python and cannot be converted, so the ONNX model takes the 6 engineered features as a float32 tensor of shape `[N, 6]`, in the order defined by `MODEL_FEATURES` in `config.py`:

```
amount, is_transfer, hour, oldbalanceOrg, oldbalanceDest, amount_to_balance
```

ONNX has no column names, only positions, so this order is the contract between Python and the .NET caller.

| | name | shape | type |
|---|---|---|---|
| input | `input` | `[N, 6]` | float32 |
| output | `label` | `[N]` | int64 (decision at 0.5, not used) |
| output | `probabilities` | `[N, 2]` | float32, column 1 = P(fraud) |

The decision threshold (0.84) is not part of the ONNX model; the caller applies it, reading the value from `models/metadata.json`.

**Export:**

```bash
python -m fraud_detection.export_onnx      # models/model.joblib → models/model.onnx
```

**Verification** (`notebooks/07_onnx_check.ipynb`). ONNX Runtime output was compared with the scikit-learn pipeline on the full test set (124,630 rows):

| check | result |
|---|---|
| max absolute difference in P(fraud) | 2.8e-6 (float32 vs float64) |
| `np.allclose(..., atol=1e-4)` | True |
| decisions changed at threshold 0.84 | 0 |
| test rows within ±0.001 of the threshold | 0 |

No test transactions lie close to the threshold, so float32 rounding cannot flip a decision on this data.




## Tests

```bash
pip install -e ".[dev]"
pytest -v
```

| File | What it checks |
|---|---|
| `test_pipeline.py` | `make_features` adds the expected columns and does not mutate the input; the pipeline fits and predicts |
| `test_api.py` | `/health`, input validation (`422` for unknown `type`, negative amounts, missing/extra fields), schema == `raw_input_columns`, API probability == pipeline probability |
| `test_golden.py` | regression tests against saved predictions (see below) |

Tests that need a trained model are skipped if `models/model.joblib` does not exist.

### Golden-file regression tests

`tests/fixtures/golden.json` holds 696 stratified test rows (fraud, legit, saturated scores,
zero sender balance, both transaction types, hour edges). Each row has the raw request body,
the expected features and the expected probability. It is generated by
`python -m fraud_detection.export_golden` (fixed seed, reproducible).

`test_golden.py` checks:
- **features** — exact match;
- **probabilities** — `rtol=1e-9` (relative, because most legit scores are ~1e-7);
- **decisions** at the threshold from `metadata.json`;
- **fixture freshness** — the model file hash must match the one stored in the fixture;
- **ONNX** (optional, needs `onnxruntime` from `dev`) — `model.onnx` vs saved float32 probabilities, `rtol=1e-6`.

**Mutation check.** Changing `+ 1` to `+ 2` in `make_features` failed the feature and probability
tests, while the model hash and the API parity test stayed green. The pickled pipeline stores
a *reference* to the feature function, not its code, so a code change silently changes predictions
of a saved model. Only the golden test detects it.

The API parity test and the golden test answer different questions: parity checks that the API
and the pipeline agree with each other; the golden test checks that the system has not changed
compared to saved predictions.

After retraining the model, regenerate the fixture, otherwise `test_golden.py` fails with
"golden.json is stale":

```bash
python -m fraud_detection.train
python -m fraud_detection.export_onnx
python -m fraud_detection.export_golden
```

# Limitations
- Scores are near-binary (legit ≤ 6e-5, flagged = 1.0) because of `scale_pos_weight`; no test row
  lies within ±0.05 of the threshold. Decision parity is therefore a weak check on its own;
  probability parity is the meaningful one.





## CI and Ruff
Ruff found 22 errors with such types: E501 (line to long), E702 (multiple statements on one line semicolon), B905 (zip without explicit strict). All is fixed.

GitHub Actions runs on every push and PR: ruff check, ruff format --check, pytest (API + golden regression tests), and docker build. The trained model (~350 KB) is committed so tests run against the real artifact; in CI, missing model files fail the build instead of skipping tests.

Verified by intentionally changing a feature formula: the golden regression tests failed in CI while the model file hash stayed unchanged.

Tests skip locally if the model isn't trained, but was noticed that in CI this would make the pipeline green without testing anything. So was committed the small model artifact and made the skip condition CI-aware: on GitHub Actions a missing model is a failure, not a skip.