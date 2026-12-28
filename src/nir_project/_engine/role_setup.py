"""Install role-aware table and norm extraction."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.norm_setup as previous
from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.frame_contract import adapt, frame_support, status_fix
from nir_project._engine.norm_details import norm_details
from nir_project._engine.norm_geometry import norm_supported
from nir_project._engine.operation_frames import sources
from nir_project._engine.source_contract import finalise, norm_finalize, norm_relation
from nir_project._engine.table_context import recover
from nir_project.baseline.gateway import Sender
from nir_project.core.normalization import name_form
from nir_project.data_io import Record

POLICY = (
    "span — целое число из spans, даже для работы из контекста: привяжи к текущей строке. "
    "work/name/type/mention — плоские строки; не вкладывай work/resource объекты. "
    "ID должны существовать в inventory той же строки, иначе дай явные имена и mention. "
    "flag.id — числовой id из draft, не W/R. При пустом draft используй add или пустые списки. "
    "Отделяй объект транспортировки/монтажа/контроля от средства и исполнителя; "
    "группа разрядов — отдельные рабочие разряды без необоснованного count; "
    "№ исполнителя не разряд. "
    "Учитывай полное имя, характеристики, марку, точную периодичность и условия по их роли. "
    "Объявление состава работы и код выбранной ГЭСН подтверждают родительскую операцию; "
    "средний разряд с чел.-ч — затраты труда, не профессия. "
    "Операционный заголовок из context наследуй только для того же объекта; "
    "не превращай вспомогательное действие в отдельный расход материала. "
    "Название работы — действие и объект; толщину помещай в attributes.thickness_mm, "
    "условия выполнения в conditions, характеристики инструмента в resource. "
    "Не заменяй корректную связь названием более широкой операции. "
    "Для подтвержденной строки ГЭСН используй work_scope, canonical_resource_name, "
    "work_attributes и execution_conditions как проверенные исходные сведения; "
    "не обрезай марку, профиль и размеры ресурса. Различай отдельный конструктивный вариант "
    "в кирпичах/слоях и условия выполнения. В контроле параметр проверки — работа, "
    "объект контроля не расходуемый ресурс. В профстандарте профессия и ее разряд "
    "действуют на явно связанные трудовые действия; уровень квалификации не разряд."
)


def configure(parallel: bool = False) -> tuple[RuntimeNamespace, RuntimeNamespace]:
    v, p = previous.configure(parallel)
    if getattr(v, "_v196_installed", False) or getattr(v, "_v197_installed", False):
        raise RuntimeError("Run v19.8 in a fresh process, separate from v19.6")
    if getattr(v, "_v198_installed", False):
        return v, p
    v._v198_installed = True
    import nir_project._engine.bounded_batches as runner
    import nir_project._engine.norm_geometry as norm_source
    import nir_project._engine.operation_scope as relation_scope

    # Prior versions silently completed missing edges from deterministic
    # table rules even on an empty model reply. Keep those rules exclusively
    # in B3; retain inventory-linked recovery and model review normally.
    import nir_project._engine.relation_quality as relation_quality

    old_improve = relation_quality.improve
    relation_quality.improve = lambda v, row, result, method, recover=True: old_improve(
        v, row, result, method, recover=False
    )
    relation_quality.list_parent = lambda row, c, main: None
    relation_scope.derived = lambda c, main: ()
    original_segments: Callable[..., list[Record]] = norm_source.segments
    norm_source.norm_details = norm_details
    norm_source.norm_relation = norm_relation

    def enriched_segments(row: Record, scoped: Callable[[Record], list[Record]]) -> list[Record]:
        cs = original_segments(row, lambda x: recover(x, scoped(x)))
        for c in cs:
            d = c.get("v195_norm", {})
            if d.get("status") == "verified":
                c["content"]["norm_selection"].update(
                    canonical_resource_name=d["resource_name"],
                    work_attributes=d.get("work_attributes", {}),
                    execution_conditions=d.get("work_conditions"),
                )
        return cs

    previous.segments = enriched_segments
    previous.finalise = norm_finalize
    previous.quality_period = lambda row, result, chunks: result
    chunks = v.segments
    before_support: Callable[..., bool] = v.entity_supported

    def support(row: Record, e: Record, kind: str, c: Record) -> bool:
        if before_support(row, e, kind, c):
            return True
        if c.get("v195_norm", {}).get("status") == "verified":
            return norm_supported(e, kind, c)
        if c.get("v195_norm", {}).get("status") in {"unresolved_unit", "unresolved_work"}:
            # Unknown measurement is not proof of no relationship. Allow a
            # literal local resource and a literal selected work heading only.
            sel = c["content"].get("norm_selection", {})
            cells = c["content"].get("cells", {})
            from nir_project._engine.norm_geometry import same_entity

            if kind == "work":
                return any(
                    same_entity(e.get("name"), s)
                    for s in (sel.get("title"), sel.get("variant"))
                    if s
                )
            if "resource_name" not in c["content"].get("incomplete_columns", []):
                from nir_project._engine.norm_geometry import MATERIAL_CODE

                unit = cells.get("unit")
                code = cells.get("resource_code")
                typ = (
                    "norm"
                    if unit == "чел.-ч"
                    else "equipment"
                    if unit == "маш.-ч"
                    else "material"
                    if code and MATERIAL_CODE.fullmatch(code)
                    else None
                )
                return kind == typ and same_entity(e.get("name"), cells.get("resource_name"))
        from nir_project._engine.resource_roles import occupational_context

        scope = occupational_context(row, c)
        if (
            scope
            and kind == "labor"
            and name_form(e.get("name", "")) == name_form(scope["profession"])
        ):
            return True
        _, facts = sources(v.method_input(row), chunks(row))
        return frame_support(e, kind, facts, c)

    v.entity_supported = support
    before_prompt: Callable[..., str] = v.prompt

    def prompt(
        row: Record,
        method: str,
        review: bool = False,
        draft: list[Record] | None = None,
        phase: str | None = None,
        inventory: Record | None = None,
    ) -> str:
        rendered = before_prompt(row, method, review, draft, phase, inventory)
        prefix, payload = rendered.rsplit("\n", 1)
        obj = json.loads(payload)
        obj["contract_policy"] = POLICY
        from nir_project._engine.resource_roles import occupational_context

        scopes = [
            {"span": c["span"], **sc}
            for c in chunks(v.method_input(row))
            if (sc := occupational_context(row, c))
        ]
        if scopes:
            obj["verified_professional_actions"] = scopes
        # The context supplied by the existing input boundary is verified;
        # do not silently discard a role declaration because main_work exists.
        ctx = row.get("context")
        if ctx and "work_context" not in obj:
            obj["work_context"] = ctx[:600]
        return prefix + "\n" + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    v.prompt = prompt
    # Normalize after raw journaling and before any legacy repair / scope filters.
    bounded: Callable[..., Record | None] = runner.p.fetch_request

    def request(
        db: sqlite3.Connection,
        method: str,
        row: Record,
        phase: str,
        model: str,
        send: Sender,
        text: str,
    ) -> Record | None:
        r = bounded(db, method, row, phase, model, send, text)
        if r is None:
            return None
        try:
            local = json.loads(text.rsplit("\n", 1)[-1])
        except (ValueError, TypeError):
            return r
        return adapt(v, v.method_input(row), phase, local, r)

    runner.p.fetch_request = request
    # Orphan work names are not an expected edge: only explicit linked work
    # and resources can require coverage. Keep all explicit link diagnostics.
    old_uncovered: Callable[..., list[Record]] = v.uncovered

    def uncovered(inv: Record, draft: list[Record]) -> list[Record]:
        linked = {x.get("work_id") for x in inv.get("links", [])}
        return [
            r
            for r in old_uncovered(inv, draft)
            if r.get("kind") != "works" or r.get("id") in linked
        ]

    v.uncovered = uncovered
    # Candidate rows can remain visible in Primary/Review, but only an
    # explicit model Inventory link may be auto-promoted without model review.
    old_add: Callable[..., Record] = v.add_table_inventory
    old_recover: Callable[..., tuple[Record, list[Record]]] = v.recover_links

    def add_table_inventory(row: Record, inventory: Record) -> Record:
        original_pairs = [(x["work_id"], x["resource_id"]) for x in inventory.get("links", [])]
        out = old_add(row, inventory)
        out["v198_model_link_pairs"] = [list(x) for x in original_pairs]
        return out

    def recover_links(
        row: Record, method: str, inventory: Record, primary: Record
    ) -> tuple[Record, list[Record]]:
        approved = {tuple(x) for x in inventory.get("v198_model_link_pairs", [])}
        selected = dict(
            inventory,
            links=[
                x
                for x in inventory.get("links", [])
                if (x["work_id"], x["resource_id"]) in approved
            ],
        )
        return old_recover(row, method, selected, primary)

    v.add_table_inventory = add_table_inventory
    v.recover_links = recover_links
    before_run: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        src = v.method_input(row)
        cs = chunks(src)
        result = before_run(db, method, src, model, send)
        if result is None:
            return None
        result = finalise(src, cs, result, method)
        if method != "B3":
            result = status_fix(result, cs)
        return result

    p.run_one = run_one
    import nir_project._engine.graph_setup as entry

    entry.ROOT = v.ROOT = p.ROOT = runner.ROOT = entry.previous.ROOT = Path("results/dev120/runs")
    old_manifest: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = old_manifest(args, rows)
        m["protocol"] = "extraction-v19.8-source-preserve"
        for name in (
            "role_setup.py",
            "operation_frames.py",
            "frame_contract.py",
            "norm_details.py",
            "table_context.py",
            "source_contract.py",
            "resource_roles.py",
        ):
            path = Path("src/nir_project/_engine") / name
            m["hashes"][path.as_posix()] = v.sha(path)
        evidence = Path("data/prepared/unit_evidence.json")
        if evidence.is_file():
            m["hashes"][evidence.as_posix()] = v.sha(evidence)
        m["v198_policy"] = "source-role-preserve-v1"
        return m

    v.manifest = manifest
    return v, p
