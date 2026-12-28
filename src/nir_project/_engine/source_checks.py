"""Offline preflight: verify corpus page digests, row offsets and structural coverage."""

from __future__ import annotations

import hashlib
from collections import Counter

from nir_project._engine.source_geometry import activate
from nir_project.core import pdf_layout as layout


def verify(require_pdf: bool = False) -> bool:
    activate()
    snap = layout.snapshot()
    pages = layout.pages()
    missing = []
    errors = []
    totals: Counter[str] = Counter()
    for doc in sorted({d for d, n in pages}):
        rows: Counter[str] = Counter()
        covered = 0
        count = sum(d == doc for d, n in pages)
        for (d, n), text in pages.items():
            if d != doc:
                continue
            page = snap["pages"].get(f"{doc}:{n}")
            if page is None:
                continue
            covered += 1
            if page["sha256"] != hashlib.sha256(text.encode()).hexdigest():
                errors.append((doc, n, "digest"))
            for r in page["rows"]:
                rows[r["kind"]] += 1
                for c in r["cells"]:
                    for w in c["words"]:
                        if text[w["start"] : w["end"]] != w["text"]:
                            errors.append((doc, n, "offset"))
                if r["kind"] == "gesn_norm":
                    rows["gesn_mapped" if r.get("norm_headers") else "gesn_unresolved"] += 1
                    for k, h in r.get("norm_headers", {}).items():
                        suffix = pages[doc, h["page"]][h["start"] : h["end"]]
                        if not k.endswith(suffix):
                            errors.append((doc, n, "norm header"))
        print(f"{doc}: {covered}/{count} PDF pages | {dict(rows)}")
        if covered != count:
            missing.append(doc)
        totals.update(rows)
    print("ALL:", dict(totals))
    if errors:
        raise SystemExit(f"Source errors: {errors[:10]}")
    if not totals["gesn_mapped"] or not totals["quality_control"]:
        raise SystemExit("Required table structure missing")
    if missing:
        print("PDF COVERAGE INCOMPLETE:", ", ".join(missing))
        if require_pdf:
            raise SystemExit("Preflight blocked: supply remaining PDFs.")
    return not missing
