"""Metrics with explicit incomplete and no-answer judgments."""

from nir_project.data_io import Record


def evaluate_query(found: list[str], relevant: set[str], judgment: str, k: int) -> Record:
    if k <= 0 or len(set(found)) != len(found):
        raise ValueError("invalid ranking")
    if judgment not in ("partial", "complete", "no_answer"):
        raise ValueError("unknown judgment")
    if (judgment == "no_answer") != (not relevant):
        raise ValueError("contradictory relevance")
    top = found[:k]
    hits = len(relevant.intersection(top))
    rank = next((i for i, fid in enumerate(top, 1) if fid in relevant), None)
    if judgment == "no_answer":
        return {"returned_no_answer": len(top)}
    prefix = "known_" if judgment == "partial" else ""
    return {
        f"{prefix}recall": hits / len(relevant),
        f"{prefix}mrr": 1 / rank if rank else 0.0,
        f"{prefix}precision_lower_bound" if prefix else "precision": hits / k,
        "hits": hits,
        "misses": len(relevant) - hits,
    }


def aggregate(trace: list[Record], cutoffs: list[int]) -> dict[str, float]:
    if not trace:
        raise ValueError("empty query set")
    result: dict[str, float] = {}
    for k in cutoffs:
        groups: dict[str, list[float]] = {}
        for row in trace:
            values = evaluate_query(row["found"], set(row["relevant"]), row["judgment"], k)
            for name, value in values.items():
                groups.setdefault(name, []).append(float(value))
        for name, values_list in groups.items():
            total = sum(values_list)
            if name in ("hits", "misses", "returned_no_answer"):
                result[f"{name}@{k}"] = total
            else:
                result[f"{name}@{k}"] = total / len(values_list)
                result[f"{name}_n@{k}"] = float(len(values_list))
    return result
