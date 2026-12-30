"""Lab gateway: explicit aliases, no parallel requests or implicit retries."""

import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Protocol

from nir_project.data_io import Record, read_jsonl

BASE_URL = "https://api.duckduck.cloud/v1"
MODELS = (
    "iairlab/qwen3-8b",
    "iairlab/qwen4-35b-a3b",
    "iairlab/qwen3.8-27b",
    "iairlab/meno-lite-0.1",
)


class Sender(Protocol):
    def __call__(self, model: str, prompt: str, max_tokens: int) -> Record: ...


def fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


class WindowClosedError(RuntimeError):
    """No new request may start outside the approved execution window."""


def error_metadata(exc: Exception) -> Record:
    """Keep useful transport metadata without storing credentials or response bodies."""
    result: Record = {"error": type(exc).__name__}
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        result["http_status"] = status
    request_id = getattr(exc, "request_id", None)
    if isinstance(request_id, str):
        result["response_id"] = request_id
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {})
    retry_after = headers.get("Retry-After") if headers is not None else None
    if isinstance(retry_after, str):
        result["retry_after"] = retry_after
    return result


class Gateway:
    def __init__(
        self,
        interval: float = 13.0,
        enable_thinking: bool | None = None,
        timeout: float = 300.0,
        end_at: datetime | None = None,
    ) -> None:
        if interval < 13:
            raise ValueError("minimum interval is 13 seconds")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if end_at is not None and end_at.tzinfo is None:
            raise ValueError("end_at requires a timezone")
        from openai import OpenAI

        self.client = OpenAI(
            api_key=os.environ["LITELLM_API_KEY"],
            base_url=BASE_URL,
            max_retries=0,
            timeout=timeout,
        )
        self.timeout = timeout
        self.end_at = end_at
        self.interval = interval
        self.enable_thinking = enable_thinking
        self.last_started: float | None = None

    def protocol(self) -> Record:
        return {
            "enable_thinking": self.enable_thinking,
            "timeout": self.timeout,
            "interval": self.interval,
        }

    def __call__(self, model: str, prompt: str, max_tokens: int) -> Record:
        if model not in MODELS:
            raise ValueError("model alias not in the approved project list")
        if self.last_started is not None:
            time.sleep(max(0.0, self.interval - (time.monotonic() - self.last_started)))
        timeout = self.timeout
        if self.end_at is not None:
            remaining = (self.end_at - datetime.now(self.end_at.tzinfo)).total_seconds()
            if remaining < timeout:
                raise WindowClosedError("Insufficient time before the approved cutoff")
        self.last_started = time.monotonic()
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=max_tokens,
            extra_body=(
                {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}
                if self.enable_thinking is not None
                else None
            ),
        )
        data = response.model_dump()
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return {
            "raw": choice["message"].get("content"),
            "finish_reason": choice.get("finish_reason"),
            "response_model": data.get("model"),
            "response_id": data.get("id"),
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "elapsed_seconds": time.perf_counter() - started,
        }


def json_answer(reply: Record) -> Record:
    if reply.get("finish_reason") != "stop":
        raise ValueError("incomplete or unexpected finish_reason")
    raw = reply.get("raw")
    if not isinstance(raw, str):
        raise ValueError("missing response content")
    raw = raw.strip()
    if raw.startswith("```json\n") and raw.endswith("\n```"):
        raw = raw[len("```json\n") : -len("\n```")]
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("response must be a JSON object")
    return value


class Journal:
    """Append one result per request; refuse a changed input or protocol."""

    def __init__(self, path: Path, protocol: Record) -> None:
        self.path = path
        self.signature = fingerprint(protocol)
        self.rows: dict[str, Record] = {}
        for row in read_jsonl(path) if path.exists() else []:
            request_id = row["request_id"]
            if row["run_signature"] != self.signature or request_id in self.rows:
                raise ValueError("journal differs from this run or contains duplicate requests")
            self.rows[request_id] = row

    def append(self, request_id: str, row: Record) -> None:
        if request_id in self.rows:
            raise ValueError("duplicate request")
        record = {**row, "request_id": request_id, "run_signature": self.signature}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.rows[request_id] = record
