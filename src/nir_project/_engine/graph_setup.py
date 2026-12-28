"""Install work hierarchy and source-grounded graph reconstruction."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.semantic_setup as previous
from nir_project._engine.work_hierarchy import official_rows, reconcile_alternatives, transform
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record

v, p = previous.v, previous.p
ROOT = Path("results/dev120/runs")
__all__ = ["ROOT", "configure", "previous"]
TRANSPORT = "sequential"


def configure() -> None:
    if getattr(v, "_v18_installed", False):
        return
    previous.configure()
    v._v18_installed = True
    v._v18_3_installed = True
    v._v18_4_installed = True
    v._v18_5_installed = True
    v._v18_7_installed = True
    v.ROOT = p.ROOT = ROOT
    old_manifest: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = old_manifest(args, rows)
        m["protocol"] = "extraction-v18.9"
        m["transport"] = TRANSPORT
        for f in (
            Path(__file__),
            Path(__file__).with_name("work_hierarchy.py"),
            Path(__file__).with_name("response_validation.py"),
            Path(__file__).with_name("native_batch.py"),
            Path(__file__).with_name("entity_graph.py"),
            Path(__file__).with_name("strict_attributes.py"),
            Path(__file__).with_name("context_graph.py"),
            Path("src/nir_project/core/pdf_layout.py"),
            Path(__file__).with_name("graph_quality.py"),
            Path(__file__).with_name("relation_validation.py"),
            Path(__file__).with_name("targeted_recovery.py"),
            Path(__file__).with_name("evidence_alignment.py"),
            Path(__file__).with_name("scope_alignment.py"),
        ):
            m["hashes"][f.resolve().relative_to(Path.cwd()).as_posix()] = v.sha(f)
        return m

    v.manifest = manifest
    old_atomic: Callable[[Path, object], None] = v.atomic

    def atomic(path: Path, data: object) -> None:
        import time

        for attempt in range(5):
            try:
                old_atomic(path, data)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.25 * (attempt + 1))

    v.atomic = atomic
    old_run: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = old_run(db, method, row, model, send)
        if result is None or method == "B3":
            return result
        from nir_project._engine.context_graph import boolean_choices

        source = v.method_input(row)
        return reconcile_alternatives(source, boolean_choices(source, transform(source, result)))

    p.run_one = run_one
    v.differences = official_rows
    old_comparison: Callable[[Path, list[Record]], Record] = p.comparison

    def comparison(out: Path, rows: list[Record]) -> Record:
        record = old_comparison(out, rows)
        from nir_project._engine.graph_quality import alternative_diagnostics

        gold = {r["fragment_id"]: r for r in rows}
        record["logical_alternatives"] = {}
        for method in p.METHODS:
            path = out / f"{method}.jsonl"
            if path.exists():
                predictions = {r["fragment_id"]: r for r in v.read_jsonl(path)}
                record["logical_alternatives"][method] = alternative_diagnostics(gold, predictions)
        from nir_project.evaluation.metrics import score

        record["attribute_ablation"] = {}
        for method in ("B0", "B1", "B2"):
            path = out / f"{method}.jsonl"
            if not path.exists():
                continue
            pred = {r["fragment_id"]: r for r in v.read_jsonl(path)}
            ids = [
                fid
                for fid in record["common_fragment_ids"]
                if fid in pred
                and "before_attribute_validation" in pred[fid].get("stage_predictions", {})
            ]
            if not ids:
                continue
            expected = {fid: gold[fid]["relations"] for fid in ids}
            record["attribute_ablation"][method] = {
                "n": len(ids),
                "scope": "accepted primary relations only for pre-validation snapshot; final "
                "includes recovery and "
                "review",
            }
            for stage in (
                "before_attribute_validation",
                "primary",
                "review",
                "before_targeted_attributes",
                "targeted_attributes",
            ):
                actual = {
                    fid: pred[fid]["stage_predictions"].get(
                        stage, pred[fid]["stage_predictions"]["review"]
                    )
                    for fid in ids
                }
                record["attribute_ablation"][method][stage] = score(expected, actual, strict=True)
        v.atomic(out / "comparison_v18.json", record)
        return record

    p.comparison = comparison
    old_inventory: Callable[..., Record] = v.checked_inventory
    old_assign: Callable[..., Record] = v.assign_ids

    def assign_ids(item: Record, inventory: Record) -> Record:
        # An unknown ID is not evidence. Only explicit names can be revalidated.
        x = dict(item)
        for field, family, name in [
            ("work_id", "works", "work"),
            ("resource_id", "resources", "name"),
        ]:
            if (
                x.get(field)
                and not any(e["id"] == x[field] for e in inventory.get(family, []))
                and isinstance(x.get(name), str)
                and x[name].strip()
                and (field == "work_id" or x.get("type") in v.KINDS)
            ):
                x.pop(field)
        return old_assign(x, inventory)

    v.assign_ids = assign_ids

    def checked_inventory(reply: Record, row: Record) -> Record:
        obj = v.json_answer(reply)
        # Retry an unsupported mention only if the entity name itself is grounded.
        # Keep the original IDs and link list; do not invent an entity or span.
        import copy

        repaired = copy.deepcopy(obj)
        chunks = {c["span"]: c for c in v.segments(row)}
        for family in ("works", "resources"):
            for e in repaired.get(family, []) if isinstance(repaired.get(family), list) else []:
                if (
                    not isinstance(e, dict)
                    or type(e.get("span")) is not int
                    or e["span"] not in chunks
                    or not isinstance(e.get("name"), str)
                ):
                    continue
                kind = "work" if family == "works" else e.get("type")
                if kind not in ("work", *v.KINDS):
                    continue
                candidate = {k: x for k, x in e.items() if k != "mention"}
                if not v.entity_supported(row, e, kind, chunks[e["span"]]):
                    if v.entity_supported(row, candidate, kind, chunks[e["span"]]):
                        e.pop("mention", None)
                    elif kind == "work":
                        # Use a literal local mention only if it describes the same action.
                        from nir_project.core.grounding import match_words

                        mention = e.get("mention")
                        if (
                            isinstance(mention, str)
                            and mention in chunks[e["span"]]["quote"]
                            and match_words(e["name"].split()[0], mention)
                        ):
                            alternative = dict(candidate, name=mention)
                            if v.entity_supported(row, alternative, kind, chunks[e["span"]]):
                                e.update(alternative)
                                e.pop("mention", None)
        result = old_inventory(dict(reply, raw=json.dumps(repaired, ensure_ascii=False)), row)
        result["quarantined_candidates"] = []
        for e in result["rejected"]:
            family = e.get("kind")
            i = e.get("index")
            if family in ("works", "resources", "link") and isinstance(i, int):
                items = obj.get("links" if family == "link" else family, [])
                if isinstance(items, list) and 0 < i <= len(items):
                    result["quarantined_candidates"].append(
                        {"family": family, "candidate": items[i - 1], "reason": e["reason"]}
                    )
        return result

    v.checked_inventory = checked_inventory
    old_edits: Callable[..., tuple[list[Record], list[Record]]] = v.edits

    def edits(
        answer: Record, base: list[Record], chunks: dict[int, Record]
    ) -> tuple[list[Record], list[Record]]:
        from nir_project._engine.work_hierarchy import review_attributes

        current, response, audit = review_attributes(base, answer, chunks)
        items, legacy_audit = old_edits(response, current, chunks)
        return items, audit + legacy_audit

    v.edits = edits
    # Keep Review enabled: skipping it requires an independent cost/quality ablation.
    import nir_project._engine.bounded_batches as runner

    runner.ROOT = ROOT
    # Repair references before v16's batch gate, not after it.
    original_request: Callable[..., Record | None] = runner.bounded_request

    def bounded_request(
        db: sqlite3.Connection,
        method: str,
        row: Record,
        phase: str,
        model: str,
        send: Sender,
        text: str,
    ) -> Record | None:
        response = original_request(db, method, row, phase, model, send, text)
        if response is None or not phase.startswith("primary_rows_"):
            return response
        try:
            payload = json.loads(text.rsplit("\n", 1)[1])
            obj = v.json_answer(response)
            from nir_project._engine.work_hierarchy import repair_references

            obj["items"] = [repair_references(x, payload["inventory"]) for x in obj["items"]]
            return dict(response, raw=json.dumps(obj, ensure_ascii=False))
        except (ValueError, KeyError, TypeError):
            return response

    runner.bounded_request = bounded_request
    runner.INSTRUCTIONS["primary"] += (
        " attributes: только явно указанные thickness_mm, reinforced, openings, finish и "
        "другие характеристики работы; "
        "conditions: дословное условие конкретной связи, не общий контекст. "
        "work_quantity/work_unit только явный объём работы; per_quantity/per_unit только "
        "база нормы. "
        "Не переносить объём работы из соседней строки. При отсутствии поля null, attributes {}. "
        "Сохраняй альтернативы с общим variant_id только при явном выборе. "
        "attribute_candidates — проверяемые поля из источника; используй только в "
        "указанной паре "
        "ID."
    )
    runner.INSTRUCTIONS["review"] += (
        " Проверь пропущенные conditions, attributes, grade и базу нормы; "
        "не заменяй отсутствующий объём работы количеством ресурса. "
        "Проверь attribute_candidates по указанной паре ID и source_span; предложи update "
        "только для данной связи. Для каждого исправления используй дословное evidence. "
        "condition_candidates — возможные условия, применяй только к соответствующей "
        "операции, не к её предпосылкам. Если есть quarantined_candidates, восстанови "
        "только подтвержденные локальным источником связи с полными именами; при "
        "неоднозначности не угадывай "
        "ID."
    )
    from nir_project._engine.response_validation import install

    install(v, runner)
    from nir_project._engine.entity_graph import install as install_graph

    install_graph(v, runner)
    from nir_project._engine.targeted_recovery import install as install_v188

    install_v188(v, runner, p)
    runner.BASE += (
        " Различай перечисление шагов основной работы и самостоятельные операции. "
        "Исполнитель осмотра относится к осмотру, а не к работе, которую разрешают после осмотра. "
        "Условия привязывай к конкретной связи. Характеристики основной работы бери из "
        "явного заголовка. "
        "Не копируй общий объём таблицы в каждую норму: различай базу нормы, объём и расход. "
        "При отсутствии подтверждения оставь null. Если ID неизвестен, верни полные "
        "work/name/type с дословным mention в том же "
        "span."
    )
