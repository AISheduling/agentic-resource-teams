"""Install model-evidence recovery for non-norm source roles."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.model_setup as previous
from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.role_recovery import install
from nir_project.data_io import Record


def configure(parallel: bool = False) -> tuple[RuntimeNamespace, RuntimeNamespace]:
    v, p = previous.configure(parallel)
    if getattr(v, "_v1911_installed", False):
        return v, p
    v._v1911_installed = True
    install(v, p)
    import nir_project._engine.bounded_batches as runner
    from nir_project._engine.source_hints import install as install_hints

    install_hints(v, runner)
    before: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = before(args, rows)
        m["protocol"] = "extraction-v19.11-role-recovery"
        for name in (
            "src/nir_project/_engine/recovery_setup.py",
            "src/nir_project/_engine/role_recovery.py",
            "src/nir_project/_engine/source_hints.py",
        ):
            m["hashes"][name] = v.sha(Path(name))
        return m

    v.manifest = manifest
    return v, p
