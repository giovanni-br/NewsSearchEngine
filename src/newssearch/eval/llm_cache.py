"""LLM call cache + cost guard for eval generation and judging.

- Cache: SQLite, keyed by SHA-256 of the canonical JSON of everything that affects
  the output (model, prompt version, system, messages, output schema, sampling
  params). Re-runs are free and reproducible; changing the prompt changes the key.
- Cost guard: a hard USD budget. Before each *uncached* call the caller passes the
  worst-case cost (input estimate + max_tokens); the call is refused if it could
  exceed the budget. Cache hits cost nothing.

Prices are passed in, not hard-coded: they are filled from the Anthropic pricing
docs when the client is wired.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def cache_key(request: dict[str, Any]) -> str:
    canonical = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class LLMCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS calls ("
                " key TEXT PRIMARY KEY, request TEXT NOT NULL, response TEXT NOT NULL,"
                " input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL,"
                " created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
            )
            self._db.commit()

    def get(self, request: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT response FROM calls WHERE key = ?", (cache_key(request),)
            ).fetchone()
        return None if row is None else dict(json.loads(row[0]))

    def put(
        self,
        request: dict[str, Any],
        response: dict[str, Any],
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO calls"
                " (key, request, response, input_tokens, output_tokens, cost_usd)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    cache_key(request),
                    json.dumps(request, sort_keys=True),
                    json.dumps(response, sort_keys=True),
                    input_tokens,
                    output_tokens,
                    cost_usd,
                ),
            )
            self._db.commit()

    def total_cost_usd(self) -> float:
        with self._lock:
            (total,) = self._db.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM calls").fetchone()
        return float(total)


@dataclass(frozen=True, slots=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1e6


class BudgetExceededError(RuntimeError):
    pass


class CostGuard:
    """Tracks spend for this run; refuses calls whose worst case would exceed budget."""

    def __init__(self, budget_usd: float, prices: dict[str, Price]) -> None:
        self.budget_usd = budget_usd
        self.prices = prices
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def check(self, model: str, est_input_tokens: int, max_output_tokens: int) -> None:
        worst = self.prices[model].cost(est_input_tokens, max_output_tokens)
        with self._lock:
            if self.spent_usd + worst > self.budget_usd:
                raise BudgetExceededError(
                    f"call could cost ${worst:.4f}; spent ${self.spent_usd:.4f} "
                    f"of ${self.budget_usd:.2f} budget"
                )

    def record(self, model: str, input_tokens: int, output_tokens: int) -> float:
        cost = self.prices[model].cost(input_tokens, output_tokens)
        with self._lock:
            self.spent_usd += cost
        return cost
