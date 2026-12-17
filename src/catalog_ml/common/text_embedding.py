"""Sentence embeddings from an open Hugging Face encoder.

Shared by Part 1 (category shortlisting) and Part 2 (item text representations
and the user text encoder backbone).
"""

from __future__ import annotations

import threading
from typing import Literal

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

PoolingName = Literal["mean", "last_token", "first_token"]


def pool_hidden_states(hidden_states: torch.Tensor, attention_mask: torch.Tensor, pooling: PoolingName) -> torch.Tensor:
    """Reduce token hidden states (batch, tokens, dim) to one vector per text."""
    if pooling == "first_token":
        return hidden_states[:, 0]
    if pooling == "last_token":
        last_token_positions = attention_mask.sum(dim=1) - 1
        batch_positions = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        return hidden_states[batch_positions, last_token_positions]
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed_states = (hidden_states * mask).sum(dim=1)
    token_counts = mask.sum(dim=1).clamp(min=1.0)
    return summed_states / token_counts


class SentenceEncoder:
    """Encodes texts into L2-normalized vectors with a frozen transformer encoder."""

    def __init__(self, model_name: str, max_tokens: int = 256, pooling: PoolingName = "mean", device: str = "cpu") -> None:
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.pooling = pooling
        self.device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).to(device)
        self._model.eval()
        self._lock = threading.Lock()

    @property
    def embedding_dimension(self) -> int:
        """Size of the vectors this encoder produces."""
        return int(self._model.config.hidden_size)

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Return a (len(texts), dim) float32 array of normalized embeddings."""
        if not texts:
            return np.zeros((0, self.embedding_dimension), dtype=np.float32)
        embedding_batches: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for batch_start in range(0, len(texts), batch_size):
                batch_texts = texts[batch_start : batch_start + batch_size]
                encoded_batch = self._tokenizer(batch_texts, padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt").to(self.device)
                hidden_states = self._model(**encoded_batch).last_hidden_state
                pooled = pool_hidden_states(hidden_states, encoded_batch["attention_mask"], self.pooling)
                normalized = torch.nn.functional.normalize(pooled, dim=-1)
                embedding_batches.append(normalized.cpu().numpy().astype(np.float32))
        return np.concatenate(embedding_batches, axis=0)
