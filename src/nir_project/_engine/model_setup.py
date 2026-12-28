"""Install model reply contracts and selected-norm recovery."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.layout_setup as previous
from nir_project._engine.batch_model_contract import install
from nir_project._engine.contracts import RuntimeNamespace
from nir_project.data_io import Record


def configure(parallel: bool = False) -> tuple[RuntimeNamespace, RuntimeNamespace]:
    v, p = previous.configure(parallel)
    if getattr(v, "_v1910_installed", False):
        return v, p
    v._v1910_installed = True
    import nir_project._engine.bounded_batches as runner

    install(v, p, runner)
    from nir_project._engine.norm_recovery import install as install_norm_recovery

    install_norm_recovery(v, p)
    before: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = before(args, rows)
        m["protocol"] = "extraction-v19.10-source-recovered"
        for name in (
            "src/nir_project/_engine/model_setup.py",
            "src/nir_project/_engine/batch_model_contract.py",
            "src/nir_project/_engine/norm_recovery.py",
            "configs/model_hints.json",
        ):
            m["hashes"][name] = v.sha(Path(name))
        return m

    v.manifest = manifest
    return v, p
