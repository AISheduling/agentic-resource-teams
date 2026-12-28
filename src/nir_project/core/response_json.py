"""Conservative decoding of one complete LLM JSON object, without content repair."""

import json
import math
import re
from typing import Any

_FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})[ \t]*([A-Za-z0-9_-]*)[ \t]*")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _invalid_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _decoder() -> json.JSONDecoder:
    return json.JSONDecoder(
        object_pairs_hook=_unique_pairs,
        parse_float=_finite_float,
        parse_constant=_invalid_constant,
    )


def _check_envelope(text: str) -> None:
    # Never choose between competing payloads or extract a member of an array.
    # An explanation can be prose, but not another structured payload.
    # Ordinary textual annotations like "[раствора]" are not JSON arrays.
    # Allow only balanced alphabetic annotations; valid JSON literals and
    # all other bracket syntax remain ambiguous.
    def drop_annotation(match: re.Match[str]) -> str:
        inner = match[1].strip()
        if inner in ("true", "false", "null"):
            return match[0]
        return ""

    text = re.sub(r"\[([A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё \t-]*)\]", drop_annotation, text)
    if any(c in text for c in "{}[]") or "```" in text or "~~~" in text:
        raise ValueError("ambiguous response envelope")


def decode_response(reply: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Accept bare JSON, one fenced object, or one object surrounded by prose.

    A successful transport/stop is required. No quote/comma/key/value repair,
    partial decoding, fuzzy extraction or selection between multiple objects.
    Caller remains responsible for task-specific schema and source checking.
    """
    if reply.get("finish_reason") != "stop":
        raise ValueError("incomplete or unexpected finish_reason")
    raw = reply.get("raw")
    if not isinstance(raw, str):
        raise ValueError("missing response content")
    raw = raw.strip().removeprefix("\ufeff").strip()
    if not raw:
        raise ValueError("empty response content")

    # First try the entire text, so JSON strings containing fences or braces
    # are not mistaken for wrapper syntax.
    decoder = _decoder()
    try:
        value = decoder.decode(raw)
    except json.JSONDecodeError:
        pass
    else:
        if not isinstance(value, dict):
            raise ValueError("response must be a JSON object")
        return value, "json"

    lines = raw.splitlines(keepends=True)
    fences = [
        (i, m) for i, line in enumerate(lines) if (m := _FENCE.fullmatch(line.rstrip("\r\n")))
    ]
    if fences:
        if len(fences) != 2:
            raise ValueError("ambiguous or unclosed Markdown fence")
        (start, opening), (end, closing) = fences
        if (
            opening[2].lower() not in ("", "json")
            or closing[2]
            or opening[1][0] != closing[1][0]
            or len(closing[1]) < len(opening[1])
        ):
            raise ValueError("invalid JSON fence")
        _check_envelope("".join(lines[:start] + lines[end + 1 :]))
        payload = "".join(lines[start + 1 : end]).strip()
        value = decoder.decode(payload)
        if not isinstance(value, dict):
            raise ValueError("response must be a JSON object")
        return value, "fenced_json"

    # No fence: find the first opening brace, decode the complete object via
    # the standard decoder, and insist that both surrounding parts are prose.
    start = raw.find("{")
    if start < 0:
        raise ValueError("no complete JSON object")
    _check_envelope(raw[:start])
    value, end = decoder.raw_decode(raw, start)
    _check_envelope(raw[end:])
    if not isinstance(value, dict):
        raise ValueError("response must be a JSON object")
    return value, "json_with_prose"


def json_answer(reply: dict[str, Any]) -> dict[str, Any]:
    return decode_response(reply)[0]
