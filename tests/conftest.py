import os

import pytest

from fraud_detection.config import MODEL_PATH

IN_CI = os.getenv("CI") == "true"
pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists() and not IN_CI,
    reason="model not trained (run train.py)",
)
