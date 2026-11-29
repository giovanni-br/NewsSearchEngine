"""Structured, cached, budget-guarded LLM calls (Anthropic Messages API)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel

from newssearch.eval.llm_cache import CostGuard, LLMCache
from newssearch.eval.pricing import PRICES

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(
        self,
        cache: LLMCache,
        guard: CostGuard,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.cache = cache
        self.guard = guard
        self._client = client
        self.calls = 0
        self.hits = 0

    @classmethod
    def from_env(cls, data_dir: Path) -> LLMClient:
        cache = LLMCache(data_dir / "eval" / "llm_cache.sqlite")
        guard = CostGuard(float(os.environ.get("NEWS_LLM_BUDGET_USD", "10")), PRICES)
        guard.spent_usd = cache.total_cost_usd()  # budget is cumulative across runs
        return cls(cache, guard)

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic()  # key from ANTHROPIC_API_KEY env var
        return self._client

    def structured(
        self,
        *,
        model: str,
        prompt_version: str,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int,
    ) -> T:
        request: dict[str, Any] = {
            "model": model,
            "prompt_version": prompt_version,
            "system": system,
            "user": user,
            "schema": schema.model_json_schema(),
            "max_tokens": max_tokens,
        }
        self.calls += 1
        cached = self.cache.get(request)
        if cached is not None:
            self.hits += 1
            return schema.model_validate(cached)

        # Re-read the shared ledger first: other processes may be spending the same
        # budget concurrently (the cache DB is the single source of truth for spend).
        self.guard.spent_usd = max(self.guard.spent_usd, self.cache.total_cost_usd())
        # Conservative input estimate (~3 chars/token) + full max_tokens as worst case.
        self.guard.check(model, (len(system) + len(user)) // 3 + 50, max_tokens)
        resp = self.client.messages.parse(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        cost = self.guard.record(model, resp.usage.input_tokens, resp.usage.output_tokens)
        if resp.stop_reason != "end_turn" or resp.parsed_output is None:
            raise LLMError(f"stop_reason={resp.stop_reason} request_id={resp._request_id}")
        parsed: T = resp.parsed_output
        self.cache.put(
            request,
            parsed.model_dump(),
            resp.usage.input_tokens,
            resp.usage.output_tokens,
            cost,
        )
        return parsed
