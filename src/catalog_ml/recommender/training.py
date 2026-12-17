"""Training pipeline for the GenRec-style recommender.

Steps: build time-split examples -> verbalize users -> encode texts -> train
the scoring head (and optionally the encoder) with a configurable loss ->
early-stop on validation MRR -> save checkpoints -> log to MLflow.

When the text encoder is frozen (the default, for modest hardware), each user
text is encoded once and cached, so each epoch only trains the scoring head.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

# Experiment tracking stays local: turn off MLflow's usage telemetry before it is imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402
import numpy as np
import torch
from pydantic import BaseModel

from catalog_ml.common.config import RecommenderSettings
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.recommender.data_preparation import CatalogItem, ItemVocabulary, RecommendationExample, TimeSplit
from catalog_ml.recommender.history_text import HistoryToTextConverter, build_item_text
from catalog_ml.recommender.model import GenRecStyleRecommender, UserTextEncoder

logger = get_logger(__name__)

ENCODING_BATCH_SIZE = 64
MAXIMUM_RATING = 5.0


@dataclass
class EncodedExamples:
    """Tensors for one split: user texts (and their pooled vectors when the encoder is frozen)."""

    user_texts: list[str]
    pooled_user_vectors: torch.Tensor | None
    target_indices: torch.Tensor
    sample_weights: torch.Tensor
    seen_item_indices: list[list[int]]


class TrainingResult(BaseModel):
    """Where the best checkpoint is and how training went."""

    best_checkpoint_path: str
    best_validation_mrr: float
    best_epoch: int
    epoch_history: list[dict[str, float]]
    mlflow_run_id: str | None


def text_cache_key(model_name: str, pooling: str, max_tokens: int, texts: list[str]) -> str:
    """Stable hash of everything that determines the encoded vectors."""
    digest = hashlib.sha256(f"{model_name}|{pooling}|{max_tokens}".encode())
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:24]


@torch.inference_mode()
def encode_texts_in_batches(text_encoder: UserTextEncoder, texts: list[str]) -> torch.Tensor:
    """Encode texts with the (frozen) encoder in batches."""
    pooled_batches = [text_encoder(texts[start : start + ENCODING_BATCH_SIZE]) for start in range(0, len(texts), ENCODING_BATCH_SIZE)]
    if not pooled_batches:
        return torch.zeros((0, text_encoder.hidden_size))
    return torch.cat(pooled_batches, dim=0)


def encode_texts_with_cache(text_encoder: UserTextEncoder, texts: list[str], cache_directory: Path) -> torch.Tensor:
    """Encode texts, reusing a cached result for the exact same inputs."""
    cache_key = text_cache_key(text_encoder.model_name, text_encoder.pooling, text_encoder.max_text_tokens, texts)
    cache_path = cache_directory / f"{cache_key}.pt"
    if cache_path.exists():
        return torch.load(cache_path)
    pooled_vectors = encode_texts_in_batches(text_encoder, texts)
    cache_directory.mkdir(parents=True, exist_ok=True)
    torch.save(pooled_vectors, cache_path)
    return pooled_vectors


def rating_to_sample_weight(rating: float, use_rating_weights: bool) -> float:
    """Reward-style weight: stronger positive signals count more (GenRec weights by reward models)."""
    return rating / MAXIMUM_RATING if use_rating_weights else 1.0


def prepare_examples(
    examples: list[RecommendationExample],
    converter: HistoryToTextConverter,
    vocabulary: ItemVocabulary,
    text_encoder: UserTextEncoder,
    settings: RecommenderSettings,
) -> EncodedExamples:
    """Verbalize users and (if the encoder is frozen) encode them once."""
    user_texts = [converter.build_user_history_text(example.history, example.context) for example in examples]
    pooled_vectors = None if settings.fine_tune_text_encoder else encode_texts_with_cache(text_encoder, user_texts, settings.feature_cache_directory)
    return EncodedExamples(
        user_texts=user_texts,
        pooled_user_vectors=pooled_vectors,
        target_indices=torch.tensor([vocabulary.index_of(example.target_item_id) for example in examples], dtype=torch.long),
        sample_weights=torch.tensor([rating_to_sample_weight(example.target_rating, settings.rating_weighted_loss) for example in examples], dtype=torch.float32),
        seen_item_indices=[[vocabulary.index_of(event.item_id) for event in example.history if event.item_id in vocabulary.index_by_item_id] for example in examples],
    )


def build_initial_item_embeddings(text_encoder: UserTextEncoder, catalog: dict[int, CatalogItem], vocabulary: ItemVocabulary, cache_directory: Path) -> torch.Tensor:
    """Encode every item's text so item embeddings start from meaningful positions (helps cold-start items)."""
    item_texts = [build_item_text(catalog[item_id]) for item_id in vocabulary.item_ids]
    return encode_texts_with_cache(text_encoder, item_texts, cache_directory)


def pooled_vectors_for_batch(model: GenRecStyleRecommender, encoded: EncodedExamples, batch_indices: torch.Tensor) -> torch.Tensor:
    """Cached vectors for a frozen encoder, or a fresh forward pass when fine-tuning."""
    if encoded.pooled_user_vectors is not None:
        return encoded.pooled_user_vectors[batch_indices]
    return model.text_encoder([encoded.user_texts[index] for index in batch_indices.tolist()])


def compute_batch_loss(
    model: GenRecStyleRecommender,
    pooled_vectors: torch.Tensor,
    target_indices: torch.Tensor,
    sample_weights: torch.Tensor,
    settings: RecommenderSettings,
    random_generator: torch.Generator,
) -> torch.Tensor:
    """Weighted cross-entropy over the full catalog, or over the target plus sampled negatives."""
    if settings.loss_name == "full_softmax":
        logits = model.scoring_head.score_all_items(pooled_vectors)
        per_example_loss = torch.nn.functional.cross_entropy(logits, target_indices, reduction="none")
    else:
        item_count = model.scoring_head.item_embeddings.num_embeddings
        negative_indices = torch.randint(0, item_count, (len(target_indices), settings.sampled_negative_count), generator=random_generator)
        candidate_indices = torch.cat([target_indices.unsqueeze(1), negative_indices], dim=1)
        logits = model.scoring_head.score_selected_items(pooled_vectors, candidate_indices)
        accidental_positive = candidate_indices[:, 1:] == target_indices.unsqueeze(1)
        logits[:, 1:] = logits[:, 1:].masked_fill(accidental_positive, float("-inf"))
        per_example_loss = torch.nn.functional.cross_entropy(logits, torch.zeros_like(target_indices), reduction="none")
    return (per_example_loss * sample_weights).sum() / sample_weights.sum()


@torch.inference_mode()
def score_examples(model: GenRecStyleRecommender, encoded: EncodedExamples, batch_size: int) -> torch.Tensor:
    """Full-catalog scores for every example, with already-seen items masked out."""
    score_batches: list[torch.Tensor] = []
    for start in range(0, len(encoded.target_indices), batch_size):
        batch_indices = torch.arange(start, min(start + batch_size, len(encoded.target_indices)))
        scores = model.scoring_head.score_all_items(pooled_vectors_for_batch(model, encoded, batch_indices)).clone()
        for row, example_index in enumerate(batch_indices.tolist()):
            seen_indices = [index for index in encoded.seen_item_indices[example_index] if index != int(encoded.target_indices[example_index])]
            if seen_indices:
                scores[row, seen_indices] = float("-inf")
        score_batches.append(scores)
    return torch.cat(score_batches, dim=0)


def mean_reciprocal_rank_from_scores(scores: torch.Tensor, target_indices: torch.Tensor) -> float:
    """MRR of the target item in each row of full-catalog scores."""
    if len(target_indices) == 0:
        return 0.0
    target_scores = scores.gather(1, target_indices.unsqueeze(1))
    ranks = (scores > target_scores).sum(dim=1) + 1
    return float((1.0 / ranks.float()).mean())


def save_checkpoint(model: GenRecStyleRecommender, vocabulary: ItemVocabulary, settings: RecommenderSettings, template_version: str, epoch: int, validation_mrr: float, checkpoint_path: Path) -> None:
    """Save everything needed to rebuild the model for inference."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "scoring_head_state": model.scoring_head.state_dict(),
            "text_encoder_state": model.text_encoder.state_dict() if settings.fine_tune_text_encoder else None,
            "item_ids": vocabulary.item_ids,
            "recommender_settings": json.loads(settings.model_dump_json()),
            "history_template_version": template_version,
            "epoch": epoch,
            "validation_mrr": validation_mrr,
        },
        checkpoint_path,
    )


def ensure_sqlite_folder_exists(tracking_uri: str) -> None:
    """Create the folder of a local 'sqlite:///path/to.db' tracking database."""
    sqlite_prefix = "sqlite:///"
    if tracking_uri.startswith(sqlite_prefix):
        Path(tracking_uri.removeprefix(sqlite_prefix)).parent.mkdir(parents=True, exist_ok=True)


def log_to_mlflow(settings: RecommenderSettings, parameters: dict[str, object]) -> str | None:
    """Start an MLflow run and log parameters; return the run ID."""
    ensure_sqlite_folder_exists(settings.mlflow_tracking_uri)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    active_run = mlflow.start_run()
    mlflow.log_params({name: str(value)[:250] for name, value in parameters.items()})
    return active_run.info.run_id


def train_recommender(
    split: TimeSplit,
    catalog: dict[int, CatalogItem],
    converter: HistoryToTextConverter,
    settings: RecommenderSettings,
    random_seed: int,
) -> TrainingResult:
    """Train the model, early-stopping on validation MRR, and return the best checkpoint."""
    torch.manual_seed(random_seed)
    random_generator = torch.Generator().manual_seed(random_seed)
    vocabulary = ItemVocabulary(list(catalog))
    text_encoder = UserTextEncoder(settings.text_encoder_model_name, settings.text_encoder_pooling, settings.max_text_tokens, settings.fine_tune_text_encoder)
    initial_item_embeddings = build_initial_item_embeddings(text_encoder, catalog, vocabulary, settings.feature_cache_directory) if settings.initialize_item_embeddings_from_text else None
    model = GenRecStyleRecommender(text_encoder, len(vocabulary), initial_item_embeddings)
    logger.info("Encoding %d training and %d validation examples", len(split.train_examples), len(split.validation_examples))
    train_data = prepare_examples(split.train_examples, converter, vocabulary, text_encoder, settings)
    validation_data = prepare_examples(split.validation_examples, converter, vocabulary, text_encoder, settings)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=settings.learning_rate, weight_decay=settings.weight_decay)
    run_id = log_to_mlflow(settings, {**settings.model_dump(), "random_seed": random_seed, "train_examples": len(split.train_examples), "catalog_size": len(vocabulary)})
    best_checkpoint_path = settings.checkpoint_directory / "best.pt"
    best_validation_mrr, best_epoch, epochs_without_improvement = -1.0, 0, 0
    epoch_history: list[dict[str, float]] = []
    try:
        for epoch in range(1, settings.epochs + 1):
            training_loss = run_training_epoch(model, train_data, optimizer, settings, random_generator)
            model.eval()
            validation_mrr = mean_reciprocal_rank_from_scores(score_examples(model, validation_data, settings.batch_size), validation_data.target_indices)
            epoch_history.append({"epoch": epoch, "training_loss": training_loss, "validation_mrr": validation_mrr})
            mlflow.log_metrics({"training_loss": training_loss, "validation_mrr": validation_mrr}, step=epoch)
            logger.info("Epoch %d: training loss %.4f, validation MRR %.4f", epoch, training_loss, validation_mrr)
            save_checkpoint(model, vocabulary, settings, converter.template.version, epoch, validation_mrr, settings.checkpoint_directory / "last.pt")
            if validation_mrr > best_validation_mrr:
                best_validation_mrr, best_epoch, epochs_without_improvement = validation_mrr, epoch, 0
                save_checkpoint(model, vocabulary, settings, converter.template.version, epoch, validation_mrr, best_checkpoint_path)
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement > settings.early_stopping_patience:
                logger.info("Early stopping after epoch %d", epoch)
                break
        mlflow.log_metrics({"best_validation_mrr": best_validation_mrr, "best_epoch": best_epoch})
    finally:
        mlflow.end_run()
    return TrainingResult(
        best_checkpoint_path=str(best_checkpoint_path),
        best_validation_mrr=best_validation_mrr,
        best_epoch=best_epoch,
        epoch_history=epoch_history,
        mlflow_run_id=run_id,
    )


def run_training_epoch(
    model: GenRecStyleRecommender,
    train_data: EncodedExamples,
    optimizer: torch.optim.Optimizer,
    settings: RecommenderSettings,
    random_generator: torch.Generator,
) -> float:
    """One pass over the shuffled training examples; returns the mean loss."""
    model.train()
    example_order = torch.randperm(len(train_data.target_indices), generator=random_generator)
    batch_losses: list[float] = []
    for start in range(0, len(example_order), settings.batch_size):
        batch_indices = example_order[start : start + settings.batch_size]
        pooled_vectors = pooled_vectors_for_batch(model, train_data, batch_indices)
        loss = compute_batch_loss(model, pooled_vectors, train_data.target_indices[batch_indices], train_data.sample_weights[batch_indices], settings, random_generator)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_losses.append(float(loss.detach()))
    return float(np.mean(batch_losses)) if batch_losses else 0.0
