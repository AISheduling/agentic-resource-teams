"""Isolate model-free tests and disable telemetry."""

import os
from pathlib import Path

import pytest

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["PYTHONUTF8"] = "1"


@pytest.fixture
def archive_dir(dataset: str) -> Path:
    """Only an absent historical bundle is optional. A supplied bundle must be usable."""
    from nir_project.pipeline import SPLITS

    root = os.environ.get("NIR_ARCHIVE_DIR")
    folder = Path(root or "results") / SPLITS[dataset][0]
    markers = ("metrics.json", "state.sqlite", "B0.jsonl", "B1.jsonl", "B2.jsonl", "B3.jsonl")
    if not root and not any((folder / name).exists() for name in markers):
        pytest.skip(f"No historical {dataset} bundle. Set NIR_ARCHIVE_DIR to its results root.")
    return folder
