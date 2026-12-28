"""Install source-grounded relation quality rules."""

from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.graph_setup as entry
from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.relation_quality import install
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record


def configure(parallel: bool = False) -> tuple[RuntimeNamespace, RuntimeNamespace]:
    entry.configure()
    v, p = entry.v, entry.p
    if getattr(v, "_v192_installed", False):
        return v, p
    v._v192_installed = True
    entry.ROOT = v.ROOT = p.ROOT = Path("results/dev120/runs")
    import nir_project._engine.bounded_batches as runner
    import nir_project._engine.semantic_setup as semantic_runtime

    runner.ROOT = semantic_runtime.ROOT = entry.ROOT
    # No change to B0/B1/B2 dictionary distinctions or attribute validator.
    # Existing stage remains; prohibit splitting a shared row norm among actions.
    runner.INSTRUCTIONS["inventory"] += (
        " Строка таблицы с общей нормой и исполнителем — одна работа для этих ресурсов; "
        "сохрани порядок и объект всей "
        "операции."
    )
    runner.INSTRUCTIONS["primary"] += (
        " Не размножай одну норму или одного исполнителя на отдельные действия одной "
        "строки. Сохраняй разные компоненты нормы, количества и альтернативы. Не связывай "
        "единицу объёма или нормативный документ как "
        "материал."
    )
    runner.INSTRUCTIONS["review"] += (
        " Проверь, что каждая связь относится к своему объекту и строке. Не добавляй связь "
        "только потому, что обе сущности присутствуют. Проверь пропущенные явные ресурсы в "
        "строках."
    )
    if parallel:
        from nir_project._engine.parallel_execution import install as parallel_install

        parallel_install()
    # Share exactly the same source scope in every method and in table recovery.
    from nir_project._engine.operation_scope import clear_catalog_choices, refine, scoped_segments
    from nir_project.core import table_roles

    v.segments = table_roles.segments = scoped_segments
    v._v188_targeted = False
    v._v191_targeted = True
    from nir_project._engine.grouped_attributes import install as install_attributes

    install_attributes(v, runner, p)
    before_quality: Callable[..., Record | None] = p.run_one

    def scope_before_quality(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = before_quality(db, method, row, model, send)
        return (
            clear_catalog_choices(v.method_input(row), result)
            if result and method != "B3"
            else result
        )

    p.run_one = scope_before_quality
    install(v, p)
    previous_run: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = previous_run(db, method, row, model, send)
        if result is None or method == "B3":
            return result
        return refine(v, v.method_input(row), result, method)

    p.run_one = run_one
    old_manifest: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = old_manifest(args, rows)
        m["protocol"] = "extraction-v19.2"
        for path in (
            Path(__file__),
            *(
                Path(__file__).with_name(n)
                for n in (
                    "relation_quality.py",
                    "operation_scope.py",
                    "attribute_validation.py",
                    "grouped_attributes.py",
                )
            ),
        ):
            m["hashes"][path.resolve().relative_to(Path.cwd()).as_posix()] = v.sha(path)
        return m

    v.manifest = manifest
    return v, p
