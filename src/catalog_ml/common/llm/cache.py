"""Disk cache for LLM responses, keyed by a hash of the full request."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from catalog_ml.common.llm.base import LLMRequest, LLMResponse


def build_cache_key(provider_name: str, model_name: str, request: LLMRequest) -> str:
    """Return a stable hash for a request on a given provider and model."""
    key_material = {
        "provider": provider_name,
        "model": model_name,
        "messages": [message.model_dump() for message in request.messages],
        "max_output_tokens": request.max_output_tokens,
        "temperature": request.temperature,
        "assistant_prefix": request.assistant_prefix,
    }
    if request.return_token_log_probabilities:
        key_material["return_token_log_probabilities"] = True
    serialized = json.dumps(key_material, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class LLMResponseCache:
    """A small SQLite-backed key/value store for LLM responses."""

    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(database_path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._connection.execute("CREATE TABLE IF NOT EXISTS responses (cache_key TEXT PRIMARY KEY, response_json TEXT NOT NULL)")
            self._connection.commit()

    def get(self, cache_key: str) -> LLMResponse | None:
        """Return the cached response for a key, or ``None``."""
        with self._lock:
            row = self._connection.execute("SELECT response_json FROM responses WHERE cache_key = ?", (cache_key,)).fetchone()
        if row is None:
            return None
        cached_response = LLMResponse.model_validate_json(row[0])
        return cached_response.model_copy(update={"from_cache": True, "latency_seconds": 0.0})

    def put(self, cache_key: str, response: LLMResponse) -> None:
        """Store a response under a key."""
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO responses (cache_key, response_json) VALUES (?, ?)",
                (cache_key, response.model_dump_json()),
            )
            self._connection.commit()
