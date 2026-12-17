"""Token and cost accounting for LLM calls."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from catalog_ml.common.data_loading import append_jsonl
from catalog_ml.common.llm.base import LLMResponse


class UsageTotals(BaseModel):
    """Running totals across all calls made by one client."""

    call_count: int = 0
    cached_call_count: int = 0
    failed_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class UsageLedgerEntry(BaseModel):
    """One row in the usage ledger file."""

    timestamp_utc: str
    purpose: str
    provider_name: str
    model_name: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    from_cache: bool
    latency_seconds: float


class UsageTracker:
    """Keeps running totals and appends one ledger row per call."""

    def __init__(self, cost_per_million_input_tokens: float, cost_per_million_output_tokens: float, ledger_path: Path | None) -> None:
        self.cost_per_million_input_tokens = cost_per_million_input_tokens
        self.cost_per_million_output_tokens = cost_per_million_output_tokens
        self.ledger_path = ledger_path
        self.totals = UsageTotals()
        self._lock = threading.Lock()

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Return the estimated cost in US dollars for a token count."""
        input_cost = input_tokens * self.cost_per_million_input_tokens / 1_000_000
        output_cost = output_tokens * self.cost_per_million_output_tokens / 1_000_000
        return input_cost + output_cost

    def record_response(self, purpose: str, response: LLMResponse) -> None:
        """Add a successful (or cached) response to the totals and the ledger."""
        cost = 0.0 if response.from_cache else self.estimate_cost(response.input_tokens, response.output_tokens)
        with self._lock:
            self.totals.call_count += 1
            if response.from_cache:
                self.totals.cached_call_count += 1
            else:
                self.totals.input_tokens += response.input_tokens
                self.totals.output_tokens += response.output_tokens
                self.totals.estimated_cost_usd += cost
        if self.ledger_path is None:
            return
        ledger_entry = UsageLedgerEntry(
            timestamp_utc=datetime.now(UTC).isoformat(),
            purpose=purpose,
            provider_name=response.provider_name,
            model_name=response.model_name,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            estimated_cost_usd=cost,
            from_cache=response.from_cache,
            latency_seconds=round(response.latency_seconds, 4),
        )
        append_jsonl(self.ledger_path, ledger_entry)

    def record_failure(self) -> None:
        """Count a call that failed after all retries."""
        with self._lock:
            self.totals.failed_call_count += 1
