"""Catalog-aware scoring model (GenRec-style).

Following the GenRec paper: a language model reads the user text and is pooled
into one hidden state ``h``; every catalog item ``i`` has a learned embedding
``e_i``; a scoring head turns ``h`` and all ``e_i`` into one score per item in a
single matrix product, so the whole catalog is scored at once.

The paper does not give the exact form of the head, so we use a linear
projection of ``h`` followed by a dot product with every item embedding, plus
a learned per-item bias and a learned temperature.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from catalog_ml.common.text_embedding import PoolingName, pool_hidden_states

# Cosine similarities lie in [-1, 1]; this fixed factor times a learned
# temperature lets the softmax over the catalog become sharp enough to train.
COSINE_SCORE_SCALE = 10.0


class UserTextEncoder(nn.Module):
    """A Hugging Face text encoder that pools a user text into one vector."""

    def __init__(self, model_name: str, pooling: PoolingName, max_text_tokens: int, trainable: bool) -> None:
        super().__init__()
        self.model_name = model_name
        self.pooling = pooling
        self.max_text_tokens = max_text_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.requires_grad_(trainable)
        self.trainable = trainable

    @property
    def hidden_size(self) -> int:
        """Size of the pooled vector."""
        return int(self.backbone.config.hidden_size)

    def forward(self, user_texts: list[str]) -> torch.Tensor:
        """Encode a batch of texts into pooled vectors of shape (batch, hidden_size)."""
        device = next(self.backbone.parameters()).device
        encoded_batch = self.tokenizer(user_texts, padding=True, truncation=True, max_length=self.max_text_tokens, return_tensors="pt").to(device)
        with torch.set_grad_enabled(self.trainable and torch.is_grad_enabled()):
            hidden_states = self.backbone(**encoded_batch).last_hidden_state
        return pool_hidden_states(hidden_states, encoded_batch["attention_mask"], self.pooling)


class CatalogScoringHead(nn.Module):
    """Scores a pooled user vector against every item embedding at once."""

    def __init__(self, user_vector_size: int, item_count: int, initial_item_embeddings: torch.Tensor | None = None) -> None:
        super().__init__()
        self.user_projection = nn.Linear(user_vector_size, user_vector_size)
        self.item_embeddings = nn.Embedding(item_count, user_vector_size)
        self.item_bias = nn.Parameter(torch.zeros(item_count))
        self.log_temperature = nn.Parameter(torch.zeros(()))
        nn.init.eye_(self.user_projection.weight)
        nn.init.zeros_(self.user_projection.bias)
        if initial_item_embeddings is not None:
            if initial_item_embeddings.shape != (item_count, user_vector_size):
                raise ValueError(f"Initial item embeddings must have shape {(item_count, user_vector_size)}, got {tuple(initial_item_embeddings.shape)}.")
            self.item_embeddings.weight.data.copy_(initial_item_embeddings)
        else:
            nn.init.normal_(self.item_embeddings.weight, std=0.02)

    def project_users(self, pooled_user_vectors: torch.Tensor) -> torch.Tensor:
        """Map pooled text vectors into the item embedding space."""
        return nn.functional.normalize(self.user_projection(pooled_user_vectors), dim=-1)

    def score_all_items(self, pooled_user_vectors: torch.Tensor) -> torch.Tensor:
        """Return (batch, item_count) scores for the whole catalog."""
        user_vectors = self.project_users(pooled_user_vectors)
        item_vectors = nn.functional.normalize(self.item_embeddings.weight, dim=-1)
        return (user_vectors @ item_vectors.T) * self.log_temperature.exp() * COSINE_SCORE_SCALE + self.item_bias

    def score_selected_items(self, pooled_user_vectors: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        """Return (batch, k) scores for a given set of item indices per user (for sampled softmax)."""
        user_vectors = self.project_users(pooled_user_vectors)
        item_vectors = nn.functional.normalize(self.item_embeddings(item_indices), dim=-1)
        dot_products = torch.einsum("bd,bkd->bk", user_vectors, item_vectors)
        return dot_products * self.log_temperature.exp() * COSINE_SCORE_SCALE + self.item_bias[item_indices]


class GenRecStyleRecommender(nn.Module):
    """User text encoder + catalog-aware scoring head."""

    def __init__(self, text_encoder: UserTextEncoder, item_count: int, initial_item_embeddings: torch.Tensor | None = None) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.scoring_head = CatalogScoringHead(text_encoder.hidden_size, item_count, initial_item_embeddings)

    def forward(self, user_texts: list[str]) -> torch.Tensor:
        """Encode user texts and score the full catalog: (batch, item_count)."""
        return self.scoring_head.score_all_items(self.text_encoder(user_texts))
