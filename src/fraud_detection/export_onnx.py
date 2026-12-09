import joblib
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

from fraud_detection import config

MODELS = config.PROJECT_ROOT / "models"


def main():
    pipe = joblib.load(MODELS / "model.joblib")  # spw549, threshold 0.84
    lgbm = pipe.named_steps["model"]

    onx = convert_lightgbm(
        lgbm,
        initial_types=[("input", FloatTensorType([None, len(config.MODEL_FEATURES)]))],
        zipmap=False,  # ooutput "probabilities" as a plain float tensor [N, 2]
        # instead of a list of {class: prob} dicts
    )
    (MODELS / "model.onnx").write_bytes(onx.SerializeToString())
    print("saved", MODELS / "model.onnx")


if __name__ == "__main__":
    main()
