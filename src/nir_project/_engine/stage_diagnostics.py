"""Source-grounded representation refinements and additive diagnostics."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.core.grounding import match_words, nums
from nir_project.core.normalization import name_form, normalize_unit
from nir_project.data_io import Record
from nir_project.evaluation.metrics import freeze, key
from nir_project.evaluation.semantic import _match_count, _metric, _resource_match, label_match


def attributes(r: Record) -> Record:
    w, s = r["work"], r["resource"]
    return {
        "work_quantity": w.get("quantity"),
        "work_unit": normalize_unit(w.get("unit")),
        "work_attributes": w.get("attributes") or None,
        **{
            k: normalize_unit(s.get(k)) if k in ("unit", "per_unit") else s.get(k)
            for k in ("grade", "count", "quantity", "unit", "per_quantity", "per_unit")
        },
        "conditions": r.get("conditions"),
        "alternative_membership": bool(r.get("variant_id")),
    }


def attribute_diagnostics(gold: Record, pred: Record) -> Record:
    """One-to-one Basic matches; unmatched relations reported separately.
    Keep the original Strict scorer and its group-level alternative semantics."""
    stats: defaultdict[str, Counter[str]] = defaultdict(Counter)
    matched = expected = actual = 0
    for fid, row in gold.items():
        groups = defaultdict(list)
        for r in pred.get(fid, {}).get("relations", []):
            groups[key(r)].append(r)
            actual += 1
        for g in row["relations"]:
            expected += 1
            choices = groups[key(g)]
            if not choices:
                continue
            ga = attributes(g)
            j = max(
                range(len(choices)),
                key=lambda j: sum(
                    freeze(x) == freeze(attributes(choices[j])[k]) for k, x in ga.items()
                ),
            )
            pa = attributes(choices.pop(j))
            matched += 1
            for k, a in ga.items():
                b = pa[k]
                field = stats[k]
                if a is None and b is None:
                    field["both_absent"] += 1
                elif freeze(a) == freeze(b):
                    field["correct"] += 1
                elif a is None:
                    field["spurious"] += 1
                elif b is None:
                    field["missing"] += 1
                else:
                    field["wrong"] += 1
    result = {}
    for name, counts in stats.items():
        denom = counts["correct"] + counts["wrong"] + counts["missing"]
        result[name] = dict(
            counts, expected_present=denom, recall=counts["correct"] / denom if denom else None
        )
    return dict(
        matched_basic=matched,
        unmatched_gold=expected - matched,
        unmatched_predictions=actual - matched,
        attributes=result,
        note="Alternative membership only; original Strict checks entire groups.",
    )


def inventory_diagnostics(gold: Record, pred: Record) -> dict[Any, Record]:
    totals: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for fid, row in gold.items():
        refs = row["relations"]
        inv = pred.get(fid, {}).get("stage_predictions", {}).get("inventory", {})
        w = {x["id"]: x["name"] for x in inv.get("works", [])}
        r = {x["id"]: (x["type"], x["name"]) for x in inv.get("resources", [])}
        gw = list(dict.fromkeys(x["work"]["name"] for x in refs))
        gr = list(dict.fromkeys((x["resource"]["type"], x["resource"]["name"]) for x in refs))
        ge = list(
            dict.fromkeys(
                (x["work"]["name"], (x["resource"]["type"], x["resource"]["name"])) for x in refs
            )
        )
        pe = list(
            dict.fromkeys(
                (w[x["work_id"]], r[x["resource_id"]])
                for x in inv.get("links", [])
                if x["work_id"] in w and x["resource_id"] in r
            )
        )
        for k, g, p, match in (
            ("works", gw, list(dict.fromkeys(w.values())), label_match),
            ("resources", gr, list(dict.fromkeys(r.values())), _resource_match),
            ("links", ge, pe, lambda a, b: label_match(a[0], b[0]) and _resource_match(a[1], b[1])),
        ):
            t = totals[k]
            t[0] += _match_count(g, p, match)
            t[1] += len(g)
            t[2] += len(p)
    return {k: _metric(*t) for k, t in totals.items()}


def diagnostics(v: RuntimeNamespace, gold: Record, pred: Record) -> Record:
    stage = {"inventory": inventory_diagnostics(gold, pred)}
    for phase in ("primary", "recovery", "review"):
        records = {
            fid: dict(fragment_id=fid, relations=r["stage_predictions"][phase], status="ok")
            for fid, r in pred.items()
            if phase in r.get("stage_predictions", {})
        }
        if records:
            stage[phase] = v.score_all(gold, records)[0]
    by_kind: dict[str, dict[str, Record]] = {}
    for fid, row in gold.items():
        kinds = {s["kind"] for s in v.segments(row)} - {"non_assertion"}
        table = bool(kinds - {"prose"})
        kind = "mixed" if table and "prose" in kinds else "table" if table else "prose"
        by_kind.setdefault(kind, {})[fid] = row
    by_type = {}
    for kind in v.KINDS:

        def subset(rows: dict[str, Record], resource_kind: str = kind) -> dict[Any, Record]:
            return {
                fid: dict(
                    r,
                    relations=[x for x in r["relations"] if x["resource"]["type"] == resource_kind],
                )
                for fid, r in rows.items()
            }

        by_type[kind] = v.score_all(subset(gold), subset(pred))[0]
    return dict(
        stage_ablation=stage,
        attributes=attribute_diagnostics(gold, pred),
        by_resource_type=by_type,
        by_source_kind={
            k: dict(
                count=len(g), metrics=v.score_all(g, {f: r for f, r in pred.items() if f in g})[0]
            )
            for k, g in by_kind.items()
        },
    )


def install(v: RuntimeNamespace, p: RuntimeNamespace) -> None:
    old_work, old_resource, old_props, old_excluded = (
        v.work_parts,
        v.resource_parts,
        v.table_properties,
        v.excluded_role,
    )
    old_report: Callable[..., Record] = v.report
    old_supported: Callable[..., bool] = v.entity_supported

    def work_parts(
        name: str, main: str | None = None, prose: bool = True, source: str = ""
    ) -> Record:
        result: Record = old_work(name, main, prose, source)
        local = name_form(name)
        result["action"] = local.split(" ", 1)[0]
        # Only strip delivery endpoints in explicit transport operations.
        if re.match(r"^(?:подача|перегрузка|доставка|перемещение)\b", local):
            short = re.split(
                r"\s+(?:из|в|на)\s+(?:автосамосвал\w*|бункер\w*|бадь\w*|контейнер\w*|ящик\w*)\b",
                local,
                maxsplit=1,
            )[0]
            if short != local:
                result["canonical_name"] = short
                if re.search(r"кладочн\w*\s+раствор", source, re.I):
                    result["canonical_name"] = re.sub(r"\bраствора\b", "кладочного раствора", short)
        # Contradictory building scopes cannot inherit a heading.
        parent = result.get("parent_work") or ""
        if ("наружн" in local and "внутренн" in parent and "наружн" not in parent) or (
            "внутренн" in local and "наружн" in parent and "внутренн" not in parent
        ):
            result["parent_work"] = None
        # Preserve operation independently of the parent and the action text.
        result["operation"] = local
        return result

    def resource_parts(
        name: str, kind: str, quote: str, cells: Record | None = None, mention: str | None = None
    ) -> Record:
        result: Record = old_resource(name, kind, quote, cells, mention)
        data = cells or {}
        full = str(data.get(kind) or result["original_name"])
        for field in ("brand", "model", "characteristics"):
            value = data.get(field)
            if (
                value
                and name_form(str(value)) != "по проекту"
                and name_form(str(value)) not in name_form(full)
            ):
                full += " " + str(value)
        result["full_name"] = full
        # Preserve explicit material grade as part of the named variety, without
        # guessing OCR characters or using gold labels.
        if (
            kind == "material"
            and data.get("brand")
            and name_form(str(data["brand"])) != "по проекту"
        ):
            brand = re.sub(r"(?<=[A-Za-zА-Яа-я])\s+(?=\d)", "", str(data["brand"]))
            if name_form(brand) not in name_form(result["canonical_name"]):
                result["canonical_name"] += " " + name_form(brand)
        return result

    def table_properties(item: Record, chunk: Record) -> Record:
        x: Record = old_props(item, chunk)
        c = chunk["content"].get("cells", {}) if isinstance(chunk["content"], dict) else {}
        incomplete = (
            chunk["content"].get("incomplete_columns", [])
            if isinstance(chunk["content"], dict)
            else []
        )
        if chunk["kind"] in ("work_volume", "labor_norm"):
            values = nums(str(c.get("work_quantity", "")))
            unit = c.get("unit")
            if (
                len(values) == 1
                and values[0] > 0
                and unit
                and not ({"work_quantity", "unit"} & set(incomplete))
            ):
                if chunk["kind"] == "work_volume":
                    x["work_quantity"], x["work_unit"] = values[0], normalize_unit(unit)
                else:
                    # Norm-table unit is the rate basis, not total work volume.
                    basis = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(\D+)", str(unit).strip())
                    if basis:
                        x["work_quantity"] = float(basis[1].replace(",", "."))
                        x["work_unit"] = normalize_unit(basis[2].strip())
        if chunk["kind"] == "prose":
            q = chunk["quote"]
            mention = x.get("mention") or x.get("name", "")
            # Only exact neighboring numbers: never take the number from another resource.
            if mention and x["type"] == "labor":
                m = re.search(r"(?<!\d)(\d+)\s+" + re.escape(mention) + r"(?!\w)", q, re.I)
                if m and int(m[1]) > 0:
                    x["count"] = int(m[1])
                m = re.search(re.escape(mention) + r"\s+(\d)\s*(?:-?го\s*)?разряд", q, re.I)
                if m:
                    x["grade"] = int(m[1])
            if mention and x["type"] in ("material", "equipment"):
                unit_pattern = r"(?:чел\.?-ч|маш\.?-ч|м[³²32]|кг|мм|см|шт\.?|т|м)"
                pattern = re.compile(
                    re.escape(mention)
                    + r"\s*[:—-]?\s*(\d+(?:[.,]\d+)?)\s*("
                    + unit_pattern
                    + r")(?!\w)",
                    re.I,
                )
                matches = list(pattern.finditer(q))
                if len(matches) == 1:
                    qn = float(matches[0][1].replace(",", "."))
                    unit = normalize_unit(matches[0][2])
                    if qn > 0:
                        if x["type"] == "equipment" and unit == "шт." and qn.is_integer():
                            x["count"] = int(qn)
                            x.pop("quantity", None)
                            x.pop("unit", None)
                        else:
                            x["quantity"], x["unit"] = qn, unit
                            suffix = q[matches[0].end() :]
                            rate = re.match(
                                r"\s*(?:на|/)[ \t]*(\d+(?:[.,]\d+)?)\s*(м[³²32]|шт\.?|т|кг)(?!\w)",
                                suffix,
                                re.I,
                            )
                            if rate and float(rate[1].replace(",", ".")) > 0:
                                x["per_quantity"], x["per_unit"] = (
                                    float(rate[1].replace(",", ".")),
                                    normalize_unit(rate[2]),
                                )
            # Unknown quantities are not inferred. Drop unsupported numeric claims,
            # including values with no occurrence in the local span.
            available = nums(q)
            for field in ("count", "grade", "quantity", "per_quantity", "work_quantity"):
                value = x.get(field)
                if value is not None:
                    try:
                        if float(str(value).replace(",", ".")) not in available:
                            x.pop(field, None)
                            if field == "quantity":
                                x.pop("unit", None)
                            if field == "per_quantity":
                                x.pop("per_unit", None)
                            if field == "work_quantity":
                                x.pop("work_unit", None)
                    except (ValueError, TypeError):
                        pass
        return x

    def excluded(work: str, resource: str, kind: str, quote: str) -> str | None:
        why: str | None = old_excluded(work, resource, kind, quote)
        if why:
            return why
        # Explicit recipient is not a performer of delivery.
        if kind == "labor" and re.match(r"^(?:подача|доставка|перегрузка)", name_form(work)):
            recipients = re.findall(r"рабоч\w* мест\w* ([а-яё-]+)", quote, re.I)
            if (
                recipients
                and any(match_words(resource, r) for r in recipients)
                and not re.search(
                    r"каменщик\w*\s+(?:пода[её]|перегружа|доставля)|(?:пода[её]|перегружа|доставля)\w*\s+каменщик",
                    quote,
                    re.I,
                )
            ):
                return "explicit_delivery_recipient_not_performer"
        return None

    def supported(row: Record, element: Record, kind: str, chunk: Record) -> bool:
        if not old_supported(row, element, kind, chunk):
            return False
        # A clearly identified table operation must not be replaced by an
        # unrelated heading or a different operation elsewhere in the fragment.
        if kind == "work" and chunk["kind"] == "labor_norm":
            c = chunk["content"].get("cells", {})
            op = str(c.get("operation", ""))
            if op and not op.casefold().startswith("то же"):
                verbs = {
                    "подача": r"подач",
                    "перегрузка": r"перегруз",
                    "укладка": r"уклад|монтаж",
                    "монтаж": r"монтаж|уклад",
                    "демонтаж": r"демонтаж|сняти",
                    "снятие": r"сняти|демонтаж",
                }
                for action, accepted in verbs.items():
                    if re.match(r"^" + action + r"\b", name_form(op)):
                        if not re.match(accepted, name_form(element["name"])):
                            return False
                        break
        return True

    def comparison(out: Path, rows: list[Record]) -> Record:
        record = old_comparison(out, rows)
        gold = {r["fragment_id"]: r for r in rows}
        record["diagnostics"] = {}
        for method in p.METHODS:
            path = out / f"{method}.jsonl"
            if path.exists():
                pred = {r["fragment_id"]: r for r in v.read_jsonl(path)}
                record["diagnostics"][method] = diagnostics(v, gold, pred)
        v.atomic(out / "comparison_v16.json", record)
        return record

    def report(
        db: sqlite3.Connection,
        method: str,
        out: Path,
        rows: list[Record],
        results: dict[str, Record],
        config: Record,
        attempts: list[Record],
        log: bool,
    ) -> Record:
        # v14 report assumes exact phase names, so do not log misleading Primary
        # scores from empty unbatched requests. Log corrected report ourselves.
        rec = old_report(db, method, out, rows, results, config, attempts, False)
        gold = {r["fragment_id"]: r for r in rows}
        rec["v16_diagnostics"] = diagnostics(v, gold, results)
        if method != "B3":
            rec["primary_metrics"] = rec["v16_diagnostics"]["stage_ablation"].get("primary", {})
            rec.pop("primary_diagnostics", None)
        phase_cost: defaultdict[str, Counter[str]] = defaultdict(Counter)
        for a in attempts:
            phase = a["phase"].split("_rows_")[0]
            phase_cost[phase]["requests"] += 1
            for k in (
                "input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "elapsed_seconds",
                "prompt_chars",
                "prompt_utf8_bytes",
            ):
                if isinstance(a.get(k), (int, float)):
                    phase_cost[phase][k] += a[k]
        rec["phase_cost"] = {k: dict(c) for k, c in phase_cost.items()}
        rec["cost"]["review_attempts"] = rec["phase_cost"].get("review", {}).get("requests", 0)
        path = out / f"{method}_report.json"
        if log and not rec.get("run_id"):
            import mlflow

            with mlflow.start_run(run_name=f"DEV-v16-{method}") as run:
                rec["run_id"] = run.info.run_id
                mlflow.log_params(
                    {
                        "protocol": config["protocol"],
                        "method": method,
                        "model": config["model"],
                        "rows": len(rows),
                        "protocol_hash": rec["protocol_hash"],
                    }
                )
                mlflow.log_metrics(
                    {
                        f"{k}_{n}": x
                        for k, g in rec["metrics"].items()
                        for n, x in g.items()
                        if isinstance(x, (int, float))
                    }
                )
                mlflow.log_metrics(
                    {f"{s}_{k}": x for s, g in rec["phase_cost"].items() for k, x in g.items()}
                )
                v.atomic(path, rec)
                mlflow.log_artifact(str(path))
                mlflow.log_artifact(str(out / "protocol.json"))
        v.atomic(path, rec)
        return rec

    old_comparison: Callable[[Path, list[Record]], Record] = p.comparison
    v.work_parts = work_parts
    v.resource_parts = resource_parts
    v.table_properties = table_properties
    v.excluded_role = excluded
    v.entity_supported = supported
    p.comparison = comparison
    v.report = report
