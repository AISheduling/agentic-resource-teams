"""Selectel transport with explicit cutoff and model checks."""

from __future__ import annotations

import os
import time
from datetime import datetime

from nir_project._engine.contracts import GatewayFactory, RuntimeNamespace
from nir_project.data_io import Record


def gateway_class(v: RuntimeNamespace) -> GatewayFactory:
    # Same API parameters as the verified DEV120 Selectel launcher.
    class SelectelGateway:
        def __init__(
            self,
            interval: float = 0.25,
            timeout: float = 120,
            end_at: datetime | None = None,
            enable_thinking: bool | None = False,
        ) -> None:
            from openai import OpenAI

            self.interval = interval
            self.timeout = timeout
            self.end_at = end_at
            self.enable_thinking = False
            self.last_started: float | None = None
            self.client = OpenAI(
                base_url="https://api.tf.selcloud.ru/v1",
                api_key=os.environ["SELECTEL_API_KEY"],
                timeout=timeout,
                max_retries=0,
            )

        def __call__(self, model: str, prompt: str, max_tokens: int) -> Record:
            if (
                self.end_at is not None
                and (self.end_at - datetime.now(self.end_at.tzinfo)).total_seconds() < self.timeout
            ):
                raise v.WindowClosedError("Cutoff reached")
            self.last_started = time.monotonic()
            start = time.perf_counter()
            response = self.client.chat.completions.create(
                model="qwen4-35b-a3b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_tokens,
                reasoning_effort="none",
            )
            data = response.model_dump()
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            if data.get("model") != "qwen4-35b-a3b-fp8":
                raise v.PausedError("Unexpected response model")
            if (details.get("reasoning_tokens") or 0) > 0:
                raise v.PausedError("Unexpected reasoning tokens")
            return {
                "raw": choice["message"].get("content"),
                "finish_reason": choice.get("finish_reason"),
                "response_model": data.get("model"),
                "response_id": data.get("id"),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "reasoning_tokens": details.get("reasoning_tokens"),
                "elapsed_seconds": time.perf_counter() - start,
                "provider": "selectel",
            }

    return SelectelGateway
