"""Disable external MLflow telemetry before any test imports MLflow."""

import os

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
