"""Model-stage contract: scoped source evidence, bounded repair, no gold or B3 output."""

# ruff: noqa: E501  # Model instructions are intentionally contiguous strings.
from __future__ import annotations

import copy
import json
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path

from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.model_repair import norm_label
from nir_project._engine.norm_geometry import same_entity
from nir_project.baseline.gateway import Sender
from nir_project.core.normalization import name_form
from nir_project.core.schema import validate
from nir_project.data_io import Record

BASE = """Извлекай утверждённые в источнике связи работа–ресурс. spans — целевые строки/фразы; evidence_by_span — их цитаты и контекст, не новые цели. main_work — возможный родитель, не назначай его автоматически каждому ресурсу. Работа = действие + объект + существенная разновидность; приём выполнения не отдельная работа, если явно относится к одной операции; контроль — самостоятельная операция; способ, условия и размеры отделяй от имени по схеме. labor — исполнитель; equipment — используемое средство или тара; material — потребляемый/встраиваемый материал; norm — затраты труда. Груз при перемещении, объект контроля, результат, номер позиции, характеристика и запрещённый ресурс не являются самостоятельными требованиями. Словари и примеры лишь подсказки, не белый список и не доказательство. Проверь каждую строку, перечисление, самостоятельную операцию и явно названный ресурс, даже если его нет в подсказках. Для "То же" разрешено только подтверждённое наследование действия/оснастки, не числа и не новый груз. Не объединяй разные операции/разряды, не сокращай конкретные названия. Только JSON.
ГЭСН: для norm_selection.status=verified_column читай ровно code, variant, work_scope/group_heading, resource_name/resource_unit и value выбранной ячейки. Заголовок и вариант задают работу; состав работ не список независимых расходов. Средний разряд с чел.-ч — трудозатраты (norm), не профессия/количество людей; маш.-ч — equipment. Измеритель нормы — база расхода, не единица материала/объём объекта. attributes.norm_code — код нормы; variant_id — только группа альтернативных ресурсов, не код нормы. П — по проекту (quantity:null); пустая/прочерк — не нулевой расход и не утверждение применения. Код ресурса берётся из строки или проверенного контекста, не выдумывай. Числа и характеристики — только из соответствующей ячейки; не переносить между вариантами. Условие применимости кода хранится в контексте варианта, а conditions относится к конкретной связи; не дублируй квалификатор заголовка в attributes."""

INSTRUCTIONS = {
    "inventory": """Сначала прочитай все spans по порядку: (1) выдели самостоятельные операции, (2) перечисли каждый явно используемый ресурс всех четырёх типов, включая каждый член списка, (3) отметь подтверждённые пары. Для работы из заголовка повтори её для span ресурса, только при явной связи. Не теряй ресурс, если связь пока неоднозначна: оставь без links. ID W1/R1 уникальны в ответе, span — целое число из spans, никогда null даже при наследовании заголовка. name — полное название, mention — дословное упоминание из строки или допустимого заголовка; у ресурса type. JSON {"works":[{"id":"W1","span":1,"name":"...","mention":"..."}],"resources":[{"id":"R1","span":1,"type":"equipment","name":"...","mention":"..."}],"links":[{"work_id":"W1","resource_id":"R1"}]}. При отсутствии сущностей — пустые массивы.""",
    "primary": """Сначала проверь каждую строку независимо от inventory, затем links и несвязанные ресурсы. Инвентарь — гипотезы, не ограничение. Для подтверждённой пары используй ID той же строки; если ID нет или имя ошибочно, дай плоские work,name,type,mention,work_mention вместо неверного ID. Не перебирай все пары. Привязка по действию в цитате либо по заголовку/ячейке именно этого ресурса; не наследуй соседний ресурс. В таблицах используй соответствующие столбцы назначения, нормы расхода и единицы; в профстандарте отделяй действие от знания, умения и требования допуска. Отдельно оцени труд (grade,count), количество/единицу ресурса (quantity,unit), базу (per_quantity,per_unit), измеритель работы (work_quantity,work_unit), attributes (свойства работы, толщину в мм, отделку, код нормы), conditions (точное условие), variant_id (общий ID для взаимоисключающих ресурсов одной операции). Не путай разряд с номером исполнителя, вместимость с расходом, марку с количеством. Сохрани полное обозначение материала/инструмента; не придумай число. Неизвестные поля можно опустить или null, attributes — объект. JSON {"items":[{"span":1,"work_id":"W1","resource_id":"R1","grade":null,"count":null,"quantity":null,"unit":null,"per_quantity":null,"per_unit":null,"work_quantity":null,"work_unit":null,"attributes":{},"conditions":null,"variant_id":null}]}.""",
    "review": """Проверь каждую запись draft по её строке и все пропуски в spans/unlinked_ids, включая ресурсы не из Inventory. Сохрани правильные связи и атрибуты. add — отдельная подтверждённая связь того же формата Primary, с точной цитатой; не повторяй существующие пары. update — только поля атрибутов по дословной цитате и числовому id draft; не меняй идентичность. drop — только доказанный дубль или явный запрет с reason duplicate/prohibition и цитатой. Для неверной работы при том же ресурсе используй update с replacement: {"id":1,"replacement":{"work":"...","name":"...","type":"equipment"},"evidence":"дословная цитата"}. Только явно подтверждённая замена при контроле, основной работе или другой транспортной операции; при сомнении flag (id,reason,evidence). При отсутствии правок верни все четыре пустых массива. JSON {"add":[],"update":[],"drop":[],"flag":[]}.""",
}

ATTR_RULE = """Проверь каждую фиксированную связь, не меняя её работу/ресурс. Для каждого id верни fields, даже если пусто; items:[] допустимо только если исправлений нет ни у одной связи. Проверяй quantity/unit, per_quantity/per_unit, grade/count, work_quantity/work_unit, conditions, attributes.<имя>. Учитывай только цитату, заголовок и явно выбранный столбец; измеритель нормы не расход, разряд не численность, марка и размер не количество, П не число. Не переносить условия/числа между строками. Условие выбора кода нормы не условие потребления ресурса. Не удалять подтверждённые поля. Для каждого изменения дословное evidence. JSON {"items":[{"id":0,"fields":[{"field":"work_unit","value":"м3","evidence":"м3"}]}]}."""

POLICIES = {"norm_policy", "contract_policy", "v199_source_policy"}


@cache
def model_hints() -> Record:
    data: Record = json.loads(Path("configs/model_hints.json").read_text(encoding="utf-8"))
    return data


def evidence(chunk: Record) -> Record:
    """Only source data already available in the common layout."""
    out = {}
    if isinstance(chunk["content"], dict):
        out["quote"] = chunk["quote"]
    for field in (
        "prior_operation",
        "work_context",
        "condition_context",
        "table_header_context",
        "verified_headers",
    ):
        value = chunk.get(field)
        if value:
            out[field] = value
    return out


def repair_norm_work(row: Record, chunks: list[Record], result: Record) -> Record:
    """Restore a selected scope from a broader literal header on a model edge.

    Require unique verified row, matching resource/type, source code and an
    actual source-supported broader work. Never synthesize a missing edge.
    """
    if result is None:
        return None
    out = copy.deepcopy(result)
    audit = []
    for r in out.get("relations", []):
        owners = [
            c
            for c in chunks
            if c.get("v195_norm", {}).get("status") == "verified" and r["quote"] in c["quote"]
        ]
        if len(owners) != 1:
            continue
        d = owners[0]["v195_norm"]
        w, res = r["work"], r["resource"]
        if res["type"] != d["resource_type"] or not norm_label(res["name"], d["resource_name"]):
            continue
        if w["attributes"].get("norm_code") not in (None, d["code"]):
            continue
        selected = d.get("work_name")
        if not selected or same_entity(w["name"], selected):
            continue
        # A complete selected operation already normalized by v19.9 is not
        # overwritten. Only broadened literal headings or variant-only labels.
        broader = [d.get(k) for k in ("title", "group_heading", "variant_source", "variant")]
        if not any(s and name_form(w["name"]) == name_form(s) for s in broader):
            continue
        previous = w["name"]
        w["name"] = selected
        if "canonical_name" in w:
            w["canonical_name"] = selected
        audit.append(
            {"before": previous, "after": selected, "code": d["code"], "span": owners[0]["span"]}
        )
    validate(out.get("relations", []), row["text"])
    out["v1910_scope_audit"] = audit
    return out


def valid_shape(v: RuntimeNamespace, reply: Record, phase: str, local: Record) -> bool:
    """Detect malformed envelopes and invalid batch references, not model misses."""
    try:
        obj = v.json_answer(reply)
        required = {
            "inventory": ("works", "resources", "links"),
            "primary": ("items",),
            "review": ("add", "update", "drop", "flag"),
        }[phase]
        if any(
            not isinstance(obj.get(k), list) or not all(isinstance(x, dict) for x in obj[k])
            for k in required
        ):
            return False
        ids = {int(k) for k in local["spans"]}
        if phase == "inventory":
            seen = {}
            for family in ("works", "resources"):
                entities = obj[family]
                keys = [x.get("id") for x in entities]
                if any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(
                    keys
                ):
                    return False
                if any(
                    type(x.get("span")) is not int
                    or x["span"] not in ids
                    or not isinstance(x.get("name"), str)
                    or not x["name"].strip()
                    or (family == "resources" and x.get("type") not in v.KINDS)
                    for x in entities
                ):
                    return False
                seen[family] = set(keys)
            return all(
                x.get("work_id") in seen["works"] and x.get("resource_id") in seen["resources"]
                for x in obj["links"]
            )
        if phase == "review":
            draft = {x["id"] for x in local.get("draft", [])}
            if any(
                type(x.get("id")) is not int or x["id"] not in draft
                for k in ("update", "drop", "flag")
                for x in obj[k]
            ):
                return False
        inv = local.get("inventory", {})
        for item in obj["items" if phase == "primary" else "add"]:
            if type(item.get("span")) is not int or item["span"] not in ids:
                return False
            for field, family, name in (
                ("work_id", "works", "work"),
                ("resource_id", "resources", "name"),
            ):
                ident = item.get(field)
                if ident and not any(
                    e["id"] == ident and e.get("span") == item["span"] for e in inv.get(family, [])
                ):
                    return False
                if not ident and not isinstance(item.get(name), str):
                    return False
            if not item.get("resource_id") and item.get("type") not in v.KINDS:
                return False
        return True
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return False


def required_rows(v: RuntimeNamespace, row: Record, local: Record) -> dict[str, set[int]]:
    """Known populated source rows, not generated relations or reference labels."""
    result = {}
    for c in v.segments(v.method_input(row)):
        if str(c["span"]) not in local.get("spans", {}):
            continue
        if c.get("v195_norm", {}).get("status") == "verified":
            result[c["span"]] = c
        elif c.get("v199_source_layout") and c["kind"] in ("material", "equipment", "labor_norm"):
            cells = c["content"].get("cells", {})
            field = {
                "material": "material",
                "equipment": "equipment",
                "labor_norm": "labor_cost_person_hour",
            }[c["kind"]]
            if cells.get(field) and field not in c["content"].get("incomplete_columns", []):
                result[c["span"]] = c
    return result


def missing_rows(
    v: RuntimeNamespace, row: Record, local: Record, obj: Record, family: str
) -> list[str]:
    missing = []
    for span, chunk in required_rows(v, row, local).items():
        if family == "inventory":
            work = any(
                e["span"] == span and v.entity_supported(row, e, "work", chunk)
                for e in obj["works"]
            )
            resource = any(
                e["span"] == span and v.entity_supported(row, e, e["type"], chunk)
                for e in obj["resources"]
            )
            covered = work and resource
        else:
            covered = False
            for item in obj["items"]:
                if item["span"] != span:
                    continue
                try:
                    e = v.assign_ids(item, local["inventory"])
                    if v.entity_supported(
                        row, {"name": e["work"]}, "work", chunk
                    ) and v.entity_supported(row, e, e["type"], chunk):
                        covered = True
                        break
                except (KeyError, ValueError, TypeError):
                    continue
        if not covered:
            missing.append(span)
    return missing


def merge_coverage(first: Record, second: Record, family: str, missing: list[str]) -> Record:
    """Only add proposals for missing rows. Preserve accepted prior proposals."""
    out = copy.deepcopy(first)
    if family == "primary":
        # Separate alternative labels from earlier, unrelated groups.
        for item in second["items"]:
            if item["span"] in missing and item not in out["items"]:
                item = copy.deepcopy(item)
                if isinstance(item.get("variant_id"), str):
                    proposed = "coverage:" + item["variant_id"]
                    occupied = {
                        x.get("variant_id") for x in out["items"] if x.get("span") not in missing
                    }
                    while proposed in occupied:
                        proposed = "coverage:" + proposed
                    item["variant_id"] = proposed
                out["items"].append(item)
        return out
    remap = {}
    for family_name, prefix in (("works", "W"), ("resources", "R")):
        existing = out[family_name]
        used = {e["id"] for e in existing}
        for e in second[family_name]:
            if e["span"] not in missing:
                continue
            match = next(
                (
                    x
                    for x in existing
                    if all(x.get(k) == e.get(k) for k in ("span", "name", "type", "mention"))
                ),
                None,
            )
            if match:
                remap[family_name, e["id"]] = match["id"]
                continue
            ident = f"{prefix}_coverage_{len(existing) + 1}"
            while ident in used:
                ident += "_"
            used.add(ident)
            remap[family_name, e["id"]] = ident
            existing.append(dict(e, id=ident))
    for link in second["links"]:
        w = remap.get(("works", link["work_id"]))
        r = remap.get(("resources", link["resource_id"]))
        if w and r and {"work_id": w, "resource_id": r} not in out["links"]:
            out["links"].append({"work_id": w, "resource_id": r})
    return out


def install(
    v: RuntimeNamespace,
    p: RuntimeNamespace,
    runner: RuntimeNamespace,
) -> None:
    runner.BASE = BASE
    runner.INSTRUCTIONS = INSTRUCTIONS.copy()
    runner.INSTRUCTIONS["primary"] += (
        " attribute_candidates — только проверяемые признаки указанной пары ID."
    )
    runner.INSTRUCTIONS["review"] += (
        " condition_candidates, attribute_candidates и quarantined_candidates — проверяемые подсказки, не доказательства."
    )
    old_prompt: Callable[..., str] = v.prompt

    def prompt(
        row: Record,
        method: str,
        review: bool = False,
        draft: list[Record] | None = None,
        phase: str | None = None,
        inventory: Record | None = None,
    ) -> str:
        rendered = old_prompt(row, method, review, draft, phase, inventory)
        prefix, payload = rendered.rsplit("\n", 1)
        obj = json.loads(payload)
        for k in POLICIES:
            obj.pop(k, None)
        chunks = v.segments(v.method_input(row))
        obj["evidence_by_span"] = {str(c["span"]): e for c in chunks if (e := evidence(c))}
        # The approved context is evidence, not a new extraction span.
        if row.get("context"):
            obj["work_context"] = row["context"]
        serialized: str = runner.dump(obj)
        return prefix + "\n" + serialized

    v.prompt = prompt
    old_local: Callable[..., Record] = runner.local_payload

    def local_payload(payload: Record, group: list[str]) -> Record:
        out = old_local(payload, group)
        # Keep all per-row context in the local batch; discard other row metadata.
        out["evidence_by_span"] = {
            k: val for k, val in payload.get("evidence_by_span", {}).items() if k in group
        }
        if "verified_professional_actions" in out:
            out["verified_professional_actions"] = [
                x for x in out["verified_professional_actions"] if str(x["span"]) in group
            ]
        return out

    runner.local_payload = local_payload

    # B1 general hints and B2 domain hints remain distinct. No suggestions
    # are treated as evidence. Filter noisy broad hints inside individual
    # clauses, not bag-of-words across an entire fragment.
    old_hints: Callable[..., Record] = v.hints

    def hints(method: str, row: Record) -> Record:
        result = old_hints(method, row)
        if method != "B2":
            return result
        from nir_project.core.grounding import match_words
        from nir_project.core.normalization import resource_aliases

        clauses = re.split(r"[;.!?\n]", row.get("text", ""))
        for kind in v.KINDS:
            if kind not in result:
                continue
            aliases = resource_aliases(kind)
            result[kind] = [
                label
                for label in result[kind]
                if any(
                    match_words(a, clause)
                    for a in [label, *[x for x, y in aliases.items() if y == name_form(label)]]
                    for clause in clauses
                    if clause
                )
            ]
        text = name_form(row.get("text", ""))
        result["role_cues"] = {
            kind: [instruction for trigger, instruction in cues.items() if trigger in text]
            for kind, cues in model_hints().items()
            if any(trigger in text for trigger in cues)
        }
        return result

    v.hints = hints

    # Bounded format/scope retry, stored by the existing journal under a
    # distinct phase and prompt digest. A successful response is never retried.
    old_request: Callable[..., Record | None] = runner.p.fetch_request

    def fetch_request(
        db: sqlite3.Connection,
        method: str,
        row: Record,
        phase: str,
        model: str,
        send: Sender,
        text: str,
    ) -> Record | None:
        reply = old_request(db, method, row, phase, model, send, text)
        family = phase.split("_", 1)[0]
        if (
            reply is None
            or family not in ("primary", "review", "inventory")
            or "_v1910_retry" in phase
        ):
            return reply
        try:
            local = json.loads(text.rsplit("\n", 1)[1])
        except (ValueError, TypeError):
            return reply
        if valid_shape(v, reply, family, local):
            # One additional model call only on uncovered verified positive
            # table rows. Empty responses remain empty if the model still
            # misses the row; nothing is copied from a deterministic extractor.
            if family in ("inventory", "primary") and not phase.endswith("_repair"):
                obj = v.json_answer(reply)
                missing = missing_rows(v, row, local, obj, family)
                if missing:
                    head, _ = text.rsplit("\n", 1)
                    focused = copy.deepcopy(local)
                    focused["recheck_spans"] = missing
                    retry = (
                        head
                        + "\nПерепроверь только строки recheck_spans: пропущены сущности или подтверждённая привязка. "
                        "Верни только объекты этих строк в той же JSON-схеме. Не домысливай значения.\n"
                        + runner.dump(focused)
                    )
                    if len(retry.encode()) <= runner.MAX_BYTES:
                        second = old_request(
                            db, method, row, phase + "_v1910_coverage", model, send, retry
                        )
                        if second is not None and valid_shape(v, second, family, local):
                            merged = merge_coverage(obj, v.json_answer(second), family, missing)
                            return dict(
                                reply, raw=runner.dump(merged), v1910_coverage_spans=missing
                            )
            return reply
        # Inventory already has an independent, targeted semantic repair.
        # Retry only malformed envelopes, not rejected grounded candidates.
        if family == "inventory":
            try:
                obj = v.json_answer(reply)
                if all(isinstance(obj.get(k), list) for k in ("works", "resources", "links")):
                    return reply
            except (ValueError, TypeError, KeyError):
                pass
        head, payload = text.rsplit("\n", 1)
        retry = (
            head
            + "\nВерни полный JSON по схеме, без пояснений. Только span и ID этой группы; исправь формат и ссылки.\n"
            + payload
        )
        if len(retry.encode()) > runner.MAX_BYTES:
            return reply
        second = old_request(db, method, row, phase + "_v1910_retry", model, send, retry)
        if second is not None and valid_shape(v, second, family, local):
            # For a syntactically valid but partly scoped reply, keep its
            # accepted objects through the legacy filter unless the retry
            # contains them all. Never replace valid items by an empty retry.
            try:
                first_obj, second_obj = v.json_answer(reply), v.json_answer(second)
                keys = (
                    ("items",)
                    if family == "primary"
                    else ("add", "update", "drop", "flag")
                    if family == "review"
                    else ()
                )
                for k in keys:
                    if not isinstance(first_obj.get(k), list):
                        continue
                    good = [item for item in first_obj[k] if isinstance(item, dict)]
                    # An exact valid old item must be retained, rather than
                    # merging competing alternatives/edit identities.
                    for item in good:
                        empty: dict[str, list[Record]] = {a: [] for a in keys}
                        empty[k] = [item]
                        test = dict(reply, raw=runner.dump(empty))
                        if valid_shape(v, test, family, local) and item not in second_obj[k]:
                            return reply
            except (ValueError, KeyError, TypeError):
                pass
            return second
        return reply

    runner.p.fetch_request = fetch_request

    # Stage-specific attributes prompt uses scoped row and the selected cell.
    import nir_project._engine.grouped_attributes as attributes

    def render(jobs: list[Record]) -> str:
        sources, relations = [], []
        for job in jobs:
            c = job["chunk"]
            source = {
                "quote": c["quote"],
                "work_context": c.get("work_context"),
                "context": c.get("condition_context", []),
                "headers": c.get("table_header_context", []),
            }
            if isinstance(c.get("content"), dict):
                source["table"] = c["content"]
            if source not in sources:
                sources.append(source)
            relations.append(
                {
                    "id": job["index"],
                    "source": sources.index(source),
                    "relation": job["item"],
                    "fields": job["fields"],
                }
            )
        payload: str = runner.dump({"sources": sources, "relations": relations})
        return ATTR_RULE + "\n" + payload

    attributes.render = render
    old_plan = attributes.plan_groups

    def plan_groups(jobs: list[Record], max_bytes: int) -> list[list[Record]]:
        # The old job planner omitted missing measurements if another field
        # triggered the request. Ask for all missing scalars in that same call.
        for job in jobs:
            fields = set(job["fields"])
            fields.update(
                field
                for field in (
                    "grade",
                    "count",
                    "quantity",
                    "unit",
                    "per_quantity",
                    "per_unit",
                    "work_quantity",
                    "work_unit",
                    "conditions",
                )
                if job["item"].get(field) is None
            )
            job["fields"] = sorted(fields)
        return old_plan(jobs, max_bytes)

    attributes.plan_groups = plan_groups
    old_run: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = old_run(db, method, row, model, send)
        if method == "B3" or result is None:
            return result
        src = v.method_input(row)
        result = repair_norm_work(src, v.segments(src), result)
        # Distinguish invalid complete model output vs transport deferral.
        result["v1910_batch_status"] = dict(
            Counter(
                b.get("status", "unknown")
                for stage in result.get("stage_batches", {}).values()
                for b in stage.get("batches", [])
            )
        )
        return result

    p.run_one = run_one
