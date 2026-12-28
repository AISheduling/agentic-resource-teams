"""Isolate model-free tests and disable telemetry."""

import os

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["PYTHONUTF8"] = "1"
