import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

from fraud_detection import config
from fraud_detection.data import load_raw, time_split, to_xy
from fraud_detection.metrics import evaluate, pick_threshold
from fraud_detection.pipeline import build_pipeline


def setup_mlflow():
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    if mlflow.get_experiment_by_name(config.EXPERIMENT) is None:
        mlflow.create_experiment(config.EXPERIMENT, artifact_location=config.MLFLOW_ARTIFACTS)
    mlflow.set_experiment(config.EXPERIMENT)


def flatten(metrics: dict) -> dict:
    out = {}
    for k1, v1 in metrics.items():
        for k2, v2 in v1.items():
            out[f"{k1}_{k2}"] = v2
    return out


def parse_args():
    ap = argparse.ArgumentParser(description="Train fraud detection model")
    ap.add_argument("--data", type=Path, default=config.DATA_PATH)
    ap.add_argument("--out", type=Path, default=config.MODELS_DIR)
    ap.add_argument(
        "--params", type=json.loads, default={}, help="e.g. '{\"scale_pos_weight\": 400}'"
    )
    ap.add_argument("--run-name", type=str, default=None, help="Name for the MLflow run")

    args = ap.parse_args()
    if not args.out.is_absolute():
        args.out = config.PROJECT_ROOT / args.out
    if not args.data.is_absolute():
        args.data = config.PROJECT_ROOT / args.data
    return args


def main():
    args = parse_args()
    setup_mlflow()
    t0 = time.perf_counter()

    with mlflow.start_run(run_name=args.run_name):
        tr, va, test = time_split(load_raw(args.data))
        X_tr, y_tr = to_xy(tr)
        X_va, y_va = to_xy(va)
        X_te, y_te = to_xy(test)

        pipe = build_pipeline(args.params).fit(X_tr, y_tr)

        p_va = pipe.predict_proba(X_va)[:, 1]
        thr = pick_threshold(y_va, p_va, X_va["amount"].to_numpy())

        p_te = pipe.predict_proba(X_te)[:, 1]
        metrics = {
            "va": evaluate(y_va, p_va, X_va["amount"].to_numpy(), thr),
            "test": evaluate(y_te, p_te, X_te["amount"].to_numpy(), thr),
        }

        print(f"{'':10}{'va':>14}{'test':>14}")
        for k in metrics["va"]:
            print(
                f"{k:10}"
                + "".join(
                    f"{metrics[s][k]:>14,.4f}"
                    if isinstance(metrics[s][k], float)
                    else f"{metrics[s][k]:>14,}"
                    for s in ("va", "test")
                )
            )
        print(f"threshold = {thr:.4f}, done in {time.perf_counter() - t0:.1f}s")

        meta = {
            "threshold": float(thr),
            "cost_fp": float(config.COST_FP),
            "split_step": config.SPLIT_STEP,
            "raw_input_columns": config.RAW_INPUT_COLUMNS,
            "model_features": config.MODEL_FEATURES,
            "metrics": metrics,
            "trained_at": datetime.now(UTC).isoformat(),
            "lgbm_params": pipe[-1].get_params(),
            "run_name": args.run_name,
        }

        mlflow.log_params(pipe[-1].get_params())
        mlflow.log_params(
            {"threshold": float(thr), "cost_fp": config.COST_FP, "split_step": config.SPLIT_STEP}
        )
        mlflow.log_metrics(flatten(metrics))

        example = X_tr.head(3).astype({"type": str})

        mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            # MLflow will use this to infer the input
            # schema and display it in the UI
            input_example=example,
            skops_trusted_types=config.SKOPS_TRUSTED_TYPES,
            pyfunc_predict_fn="predict_proba",
        )
        mlflow.log_dict(meta, "metadata.json")

        args.out.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, args.out / "model.joblib")

        with open(args.out / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
