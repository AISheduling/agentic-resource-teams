"""Decode structured model replies using explicitly bound runtime dependencies."""

from types import ModuleType
from typing import Protocol

from nir_project.data_io import Record


class Parser(Protocol):
    def __call__(
        self,
        row: Record,
        reply: Record,
        method: str = "B0",
        base: list[Record] | None = None,
        inventory: Record | None = None,
        preserve_ids: bool = False,
    ) -> Record: ...


def bind_parser(runtime: ModuleType) -> Parser:
    """Bind the parser to the shared, mutable extraction runtime."""

    def parse(
        row: Record,
        reply: Record,
        method: str = "B0",
        base: list[Record] | None = None,
        inventory: Record | None = None,
        preserve_ids: bool = False,
    ) -> Record:
        chunks = {s["span"]: s for s in runtime.segments(row)}
        inv = inventory or {}
        rejected = []
        filtered = []
        repairs = []
        accepted: list[Record] = []
        rels = []
        seen: dict[str, int] = {}
        edit_audit = []
        attribute_audit: list[Record] = []
        before_validation = []
        try:
            answer = runtime.json_answer(reply)
            if base is None:
                flat = answer.get("items")
                if not isinstance(flat, list):
                    raise ValueError("missing items")
            else:
                flat, edit_audit = runtime.edits(answer, base, chunks)
        except (ValueError, TypeError, KeyError, RecursionError) as e:
            return {
                **runtime.prediction_record(row, []),
                "status": "invalid_response",
                "error_detail": str(e)[:160],
                "draft": [],
                "filtered": [],
                "repairs": [],
                "rejected_relations": [],
                "edit_audit": [],
            }
        for i, element in enumerate(flat):
            try:
                if not isinstance(element, dict):
                    raise ValueError("invalid item")
                x = {
                    k: element[k]
                    for k in runtime.BASIC_FIELDS
                    + runtime.EXTRA
                    + ("work_id", "resource_id", "mention", "work_mention")
                    if k in element
                }
                n = x.get("span")
                if isinstance(n, str) and runtime.re.fullmatch(r"[1-9]\d{0,4}", n):
                    n = int(n)
                if type(n) is not int or n not in chunks:
                    raise ValueError("invalid span")
                x["span"] = n
                chunk = chunks[n]
                q = chunk["quote"]
                if chunk["kind"] == "non_assertion" or runtime.reason(q) in (
                    "contents",
                    "prohibition",
                    "title",
                ):
                    filtered.append({"reason": "non_assertion", "item": x})
                    continue
                if x.get("work") == "@":
                    x["work"] = runtime.main_context(row)
                x = runtime.assign_ids(x, inv)
                if not all(
                    isinstance(x.get(k), str) and x[k].strip() for k in ("work", "name", "type")
                ):
                    raise ValueError("missing work, name or type")
                if x["type"] not in runtime.KINDS:
                    raise ValueError("invalid type")
                if not runtime.entity_supported(
                    row, dict(name=x["work"], mention=x.get("work_mention")), "work", chunk
                ):
                    raise ValueError("unsupported work")
                original_type = x["type"]
                content = chunk["content"]
                source_cells = content.get("cells", {}) if isinstance(content, dict) else {}
                correction = runtime.type_conflict(
                    x["name"], original_type, q, source_cells, method
                )
                if correction:
                    x["type"] = correction["corrected_type"]
                    repairs.append(
                        {
                            "index": i,
                            "reason": "resource_type_correction",
                            **correction,
                            "evidence": q,
                        }
                    )
                if not runtime.entity_supported(row, x, x["type"], chunk):
                    raise ValueError("unsupported resource")
                excluded = runtime.excluded_role(x["work"], x["name"], x["type"], q)
                if excluded:
                    filtered.append({"reason": excluded, "item": x})
                    continue
                if chunk["kind"] == "labor_norm" and runtime.re.match(
                    r"^то же\b", str(source_cells.get("operation", "")), runtime.re.I
                ):
                    continuation_policy = runtime.__dict__.get("continuation_policy")
                    if continuation_policy is not None:
                        x = continuation_policy(x, chunk)
                    else:
                        local = str(source_cells.get("operation", ""))
                        prior = (chunk.get("prior_operation") or {}).get("text", "")
                        if not runtime.re.search(r"\bподача\b", prior, runtime.re.I):
                            raise ValueError("unresolved continuation operation")
                        from nir_project.core.grounding import match_words

                        cargo = runtime.re.split(
                            r"\s+(?:до|по|при|на поддон)\b",
                            runtime.re.sub(r"^то же\s*", "", local, flags=runtime.re.I),
                            maxsplit=1,
                            flags=runtime.re.I,
                        )[0].strip()
                        if not cargo or not match_words(cargo, x["work"]):
                            raise ValueError("continuation must identify the current cargo")
                        if x["type"] == "material":
                            raise ValueError("transport cargo is not consumed material")
                        if x["type"] == "labor" and not match_words(x["name"], local):
                            raise ValueError("performer not stated in current row")
                        for field in (
                            "count",
                            "quantity",
                            "per_quantity",
                            "per_unit",
                            "work_quantity",
                            "work_unit",
                            "grade",
                        ):
                            if x["type"] != "norm" or field != "quantity":
                                x.pop(field, None)
                if runtime.__dict__.get("_v18_3_installed"):
                    from nir_project._engine.strict_attributes import ANAPHORA

                    # Adjacent clauses are admissible only for explicit continuation of
                    # the same operation; never borrow table rows or arbitrary numbers.
                    context = []
                    if chunk["kind"] == "prose":
                        for adjacent in (chunks.get(n + 1),):
                            if (
                                adjacent
                                and adjacent["kind"] == "prose"
                                and ANAPHORA.search(adjacent["quote"])
                            ):
                                context.append(adjacent["quote"])
                    before_attrs = {k: x.get(k) for k in runtime.EXTRA if k in x}
                    if runtime.__dict__.get("_v18_4_installed"):
                        from nir_project._engine.context_graph import scoped_chunk

                        scoped = scoped_chunk(row, x, chunk, chunks, inv)
                        if runtime.__dict__.get("_v18_6_installed"):
                            from nir_project._engine.relation_validation import validate

                            x, decisions = validate(x, scoped)
                            attribute_audit.extend(dict(d, index=i, span=n) for d in decisions)
                        else:
                            x = runtime.table_properties(x, scoped)
                    else:
                        x = runtime.table_properties(
                            x,
                            dict(chunk, work_context=row.get("context"), condition_context=context),
                        )
                    for field, prior in before_attrs.items():
                        if field != "variant_id" and prior is not None and prior != x.get(field):
                            repairs.append(
                                {
                                    "index": i,
                                    "reason": "source_attribute_revalidated",
                                    "field": field,
                                    "before": prior,
                                    "after": x.get(field),
                                }
                            )
                else:
                    x = runtime.table_properties(x, chunk)
                content = chunk["content"]
                if isinstance(content, dict):
                    cells = content["cells"]
                    if (
                        chunk["kind"] in ("materials", "materials_per_m3", "equipment")
                        and x["type"] in ("material", "equipment")
                        and (
                            "quantity" not in cells
                            or "quantity" in content.get("incomplete_columns", [])
                        )
                    ):
                        for field in ("count", "quantity", "per_quantity", "per_unit"):
                            if field in x:
                                repairs.append(
                                    {
                                        "index": i,
                                        "reason": "quantity absent or incomplete in PDF cell",
                                        "field": field,
                                    }
                                )
                                x.pop(field)
                if chunk["kind"] == "labor_norm" and x["type"] != "norm":
                    for field in (
                        ("quantity", "unit", "per_quantity", "per_unit")
                        if runtime.__dict__.get("_v18_installed")
                        else ("count", "quantity", "unit", "per_quantity", "per_unit")
                    ):
                        if field in x:
                            repairs.append(
                                {
                                    "index": i,
                                    "reason": "labor_table_work_quantity_not_resource_quantity",
                                    "field": field,
                                }
                            )
                            x.pop(field)
                raw_item = dict(
                    x,
                    edge_uid=element.get("edge_uid", f"E{i + 1}")
                    if base is not None or preserve_ids
                    else f"E{i + 1}",
                )
                raw_item["type"] = original_type
                wp = runtime.work_parts(
                    x["work"], runtime.main_context(row), chunk["kind"] == "prose", q
                )
                cells = content.get("cells", {}) if isinstance(content, dict) else {}
                rp = runtime.resource_parts(
                    x["name"],
                    x["type"],
                    q,
                    cells if x["type"] in ("material", "equipment") and x["type"] in cells else {},
                    x.get("mention"),
                )
                if correction:
                    rp["type_correction"] = correction
                if x["type"] == "labor" and rp["technical_characteristics"].get("grade"):
                    match = runtime.re.search(r"\d+", rp["technical_characteristics"]["grade"])
                    if match and not x.get("grade") and not runtime.__dict__.get("_v18_installed"):
                        x["grade"] = int(match.group())
                x["work"] = wp["canonical_name"]
                x["name"] = rp["canonical_name"]
                if method != "B0":
                    x["name"] = runtime.read_config(runtime.GENERAL)["aliases"].get(
                        runtime.name_form(x["name"]), x["name"]
                    )
                if method == "B2":
                    x["name"] = runtime.resource_name(
                        x["name"], x["type"], (row.get("context") or "") + " " + q
                    )
                    x["work"] = runtime.work_name(x["work"], row.get("context"))
                    if (
                        x["type"] == "equipment"
                        and x["name"] in ("ящик", "ящики")
                        and runtime.re.search(r"раствор", q, runtime.re.I)
                        and runtime.re.search(r"в ящик", q, runtime.re.I)
                    ):
                        x["name"] = "ящик для раствора"
                one = runtime.parse_compact(
                    row,
                    {
                        "finish_reason": "stop",
                        "raw": runtime.json.dumps({"items": [dict(x, quote=q)]}, allow_nan=False),
                    },
                )
                if not one["relations"]:
                    raise ValueError(one["rejected_relations"][0]["reason"])
                rel = one["relations"][0]
                key = runtime.json.dumps(
                    [
                        n,
                        rel["work"],
                        rel["resource"],
                        rp["brand"],
                        rp["model"],
                        rp["technical_characteristics"],
                        rel["conditions"],
                        rel["variant_id"],
                        x.get("resource_id") if "_norm_" in str(x.get("resource_id", "")) else None,
                    ],
                    sort_keys=True,
                )
                if key in seen:
                    previous = accepted[seen[key]]
                    if all(
                        not previous.get(field)
                        or not raw_item.get(field)
                        or previous[field] == raw_item[field]
                        for field in ("work_id", "resource_id")
                    ):
                        for field in ("work_id", "resource_id"):
                            if not previous.get(field) and raw_item.get(field):
                                previous[field] = raw_item[field]
                    continue
                seen[key] = len(accepted)
                accepted.append(raw_item)
                wp["canonical_name"] = rel["work"]["name"]
                rp["canonical_name"] = rel["resource"]["name"]
                rel["work"].update(wp)
                rel["resource"].update(rp)
                rels.append(rel)
                if runtime.__dict__.get("_v18_6_installed") or runtime.__dict__.get(
                    "_v1912_capture_raw_attributes"
                ):
                    from copy import deepcopy

                    from nir_project.core.schema import normalize_representation

                    raw_rel = deepcopy(rel)
                    for field in ("grade", "count", "quantity", "unit", "per_quantity", "per_unit"):
                        raw_rel["resource"][field] = before_attrs.get(field)
                    raw_rel["work"]["attributes"] = before_attrs.get("attributes") or {}
                    raw_rel["work"]["quantity"] = before_attrs.get("work_quantity")
                    raw_rel["work"]["unit"] = before_attrs.get("work_unit")
                    raw_rel["conditions"] = before_attrs.get("conditions")
                    try:
                        before_validation.append(normalize_representation(raw_rel))
                    except (ValueError, TypeError, KeyError, AttributeError):
                        attribute_audit.append(dict(index=i, status="raw_schema_invalid"))
                if runtime.__dict__.get("_v18_3_installed"):
                    rel["source_attributes_validated"] = True
                    if runtime.__dict__.get("_v18_4_installed"):
                        from nir_project._engine.context_graph import (
                            scoped_technical,
                            typed_conditions,
                        )

                        rel["resource"]["source_properties"] = scoped_technical(
                            x | {"name": rp.get("original_name", x["name"])}, scoped
                        )
                        rel["condition_candidates"] = typed_conditions(x, scoped)
                        if runtime.__dict__.get("_v18_5_installed") and isinstance(
                            chunk["content"], dict
                        ):
                            rel["table_quality"] = {
                                "partial": bool(chunk["content"].get("partial")),
                                "unknown_columns": chunk["content"].get("incomplete_columns", []),
                                "verified_headers": chunk.get("verified_headers", []),
                            }
                    source_work = next(
                        (
                            e
                            for e in inv.get("works", [])
                            if e["id"] == raw_item.get("work_id") and e.get("source_span")
                        ),
                        None,
                    )
                    if source_work and source_work["source_span"] in chunks:
                        origin = chunks[source_work["source_span"]]
                        rel["work_evidence"] = {
                            "span": origin["span"],
                            "quote": origin["quote"],
                            "start": origin["start"],
                            "end": origin["end"],
                        }
                if row.get("text_locator"):
                    loc = row["text_locator"]
                    rel["evidence_locator"] = dict(
                        doc_id=loc["doc_id"],
                        page=loc["page"],
                        start=loc["start"] + chunk["start"],
                        end=loc["start"] + chunk["end"],
                        offset_basis=loc["offset_basis"],
                        quote=q,
                    )
                if isinstance(content, dict):
                    from nir_project.core.table_roles import row_uid

                    rel["table_row_uid"] = row_uid(row, chunk)
                    if chunk["kind"] == "labor_norm" and x["type"] == "norm":
                        from nir_project.core.grounding import nums

                        costs = nums(cells.get("labor_cost_person_hour", ""))
                        times = nums(cells.get("time_norm", ""))
                        ident = x.get("resource_id", "")
                        component = runtime.re.search(r"_norm_(\d+)$", ident)
                        pos = (
                            int(component.group(1)) - 1
                            if component
                            else (0 if len(costs) == 1 else None)
                        )
                        if pos is not None and 0 <= pos < len(costs):
                            rel["norm_component"] = {
                                "index": pos + 1,
                                "labor_cost_person_hour": costs[pos],
                                "time_norm_raw": times[pos] if len(times) == len(costs) else None,
                                "work_quantity_raw": cells.get("work_quantity"),
                                "work_unit_raw": cells.get("unit"),
                            }
                if chunk.get("pdf_cells"):
                    rel["pdf_evidence"] = chunk["pdf_cells"]
                if chunk.get("prior_operation"):
                    rel["prior_operation_evidence"] = chunk["prior_operation"]
                repairs.extend(dict(r, index=i) for r in one["repairs"])
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                OverflowError,
                RecursionError,
            ) as e:
                rejection = {"index": i, "reason": str(e)[:150]}
                if runtime.__dict__.get("_v1912_capture_raw_attributes") and isinstance(
                    element, dict
                ):
                    rejection["item"] = element
                rejected.append(rejection)
        status = (
            ("partial" if rels else "invalid_response") if rejected else ("ok" if rels else "empty")
        )
        record = runtime.prediction_record(row, [])
        record["relations"] = rels
        return {
            **record,
            "status": status,
            "draft": accepted,
            "filtered": filtered,
            "repairs": repairs,
            "rejected_relations": rejected,
            "edit_audit": edit_audit,
            "attribute_audit": attribute_audit,
            "before_attribute_validation": before_validation,
        }

    return parse
