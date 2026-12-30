"""Independent, conservative structured matching; not a human/LLM semantic judge."""

from collections.abc import Callable
from typing import Any

from nir_project.core.grounding import similar, tokens

Record = dict[str, Any]


def _match_count(gold: list[Any], pred: list[Any], compatible: Callable[[Any, Any], bool]) -> int:
    # Maximum one-to-one matching (no repeated credit for one prediction).
    edges = [[j for j, p in enumerate(pred) if compatible(g, p)] for g in gold]
    owners: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or augment(owners[j], seen):
                owners[j] = i
                return True
        return False

    return sum(augment(i, set()) for i in range(len(gold)))


def _forms(label: str) -> list[str]:
    # Only small explicit task-independent synonym/inflection groups.
    exact = {
        "проверка": "контроль",
        "проверки": "контроль",
        "демонтаж": "снятие",
        "распалубка": "снятие опалубки",
        "трудозатраты": "затраты труда",
    }
    return tokens(" ".join(exact.get(t, t) for t in tokens(label)))


def label_match(a: str, b: str) -> bool:
    aa, bb = _forms(a), _forms(b)
    if aa == bb:
        return True
    # Retain polarity and all modifiers. Different word counts are not
    # accepted as semantic matches through arbitrary substring coverage.
    if not aa or len(aa) != len(bb):
        return False

    def same(x: str, y: str) -> bool:
        if x == y:
            return True
        # shared prefix heuristic must not merge opposite scope/material classes
        if x.isdigit() or y.isdigit():
            return False
        for group in (
            ("внутрен", "наружн"),
            ("полнотел", "пустотел"),
            ("цемент", "извест"),
            ("подач", "перегруз"),
        ):
            if any(x.startswith(a) and y.startswith(b) for a in group for b in group if a != b):
                return False
        return similar(x, y)

    return _match_count(aa, bb, same) == len(aa)


def _work(r: Record) -> str:
    name: str = r["work"]["name"]
    return name


def _res(r: Record) -> tuple[str, str]:
    x = r["resource"]
    return x["type"], x["name"]


def _resource_match(a: tuple[str, str], b: tuple[str, str]) -> bool:
    return a[0] == b[0] and label_match(a[1], b[1])


def _link_match(a: Record, b: Record) -> bool:
    return (
        a["relation"] == b["relation"]
        and label_match(_work(a), _work(b))
        and _resource_match(_res(a), _res(b))
    )


def _metric(tp: int, g: int, p: int) -> Record:
    return dict(
        tp=tp,
        fp=p - tp,
        fn=g - tp,
        precision=tp / p if p else None,
        recall=tp / g if g else None,
        f1=2 * tp / (g + p) if g + p else None,
    )


def semantic_scores(gold: dict[str, Record], pred: dict[str, Record]) -> dict[str, Record]:
    link = work = res = inventory = conditional_link = 0
    cg = cp = 0
    gl = pl = gw = pw = gr = pr = gi = pi = 0
    for fid, g in gold.items():
        a = g["relations"]
        record = pred.get(fid, {})
        b = record.get("relations", []) if record.get("status") != "invalid_response" else []
        link += _match_count(a, b, _link_match)
        gl += len(a)
        pl += len(b)
        aw = list(dict.fromkeys(_work(x) for x in a))
        bw = list(dict.fromkeys(_work(x) for x in b))
        ar = list(dict.fromkeys(_res(x) for x in a))
        br = list(dict.fromkeys(_res(x) for x in b))
        work += _match_count(aw, bw, label_match)
        gw += len(aw)
        pw += len(bw)
        res += _match_count(ar, br, _resource_match)
        gr += len(ar)
        pr += len(br)
        # Conditional graph quality: separate omissions of endpoints from
        # wrong work-resource assignment when both endpoints were present.
        ga = [
            x
            for x in a
            if any(label_match(_work(x), w) for w in bw)
            and any(_resource_match(_res(x), r) for r in br)
        ]
        pb = [
            x
            for x in b
            if any(label_match(_work(x), w) for w in aw)
            and any(_resource_match(_res(x), r) for r in ar)
        ]
        conditional_link += _match_count(ga, pb, _link_match)
        cg += len(ga)
        cp += len(pb)
        if "inventory" in record:
            inv = list(
                dict.fromkeys(
                    (x["type"], x["name"]) for x in record["inventory"].get("resources", [])
                )
            )
            inventory += _match_count(ar, inv, _resource_match)
            gi += len(ar)
            pi += len(inv)
    return {
        "semantic_structured": _metric(link, gl, pl),
        "semantic_work_entities": _metric(work, gw, pw),
        "semantic_resource_entities": _metric(res, gr, pr),
        "semantic_inventory_resources": _metric(inventory, gi, pi),
        "semantic_link_given_entities": _metric(conditional_link, cg, cp),
    }
