"""Install semantic relation cleanup."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.bounded_batches as previous
from nir_project._engine.semantic_cleanup import install
from nir_project.data_io import Record

v, p = previous.v, previous.p
ROOT = Path("results/dev120/runs")
old_manifest: Callable[..., Record] = previous.manifest


def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
    result = old_manifest(args, rows)
    result["protocol"] = "extraction-v17"
    for path in (Path(__file__), Path(__file__).with_name("semantic_cleanup.py")):
        result["hashes"][path.resolve().relative_to(Path.cwd()).as_posix()] = v.sha(path)
    return result


def configure() -> None:
    previous.configure()
    v.ROOT = p.ROOT = previous.ROOT = ROOT
    v.manifest = manifest
    install(v, p, previous)
