"""Shared test fixtures: isolated settings, a hashing text encoder and scripted fake LLMs."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from catalog_ml.common.config import Settings, load_settings
from catalog_ml.common.llm import FakeProvider, LLMClient, LLMRequest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_LINE_PATTERN = re.compile(r"^(\d+)\. (.+?): (.*)$", re.MULTILINE)
TITLE_LINE_PATTERN = re.compile(r"^Title: (.*)$", re.MULTILINE)
WORD_PATTERN = re.compile(r"[a-z]+")
HASHED_VECTOR_SIZE = 512


def words_of(text: str) -> set[str]:
    """Lowercase words of a text, with a trailing plural 's' removed."""
    return {word.rstrip("s") for word in WORD_PATTERN.findall(text.lower()) if len(word) > 2}


def hashing_encode(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-words embedding, so tests never download a model."""
    vectors = np.zeros((len(texts), HASHED_VECTOR_SIZE), dtype=np.float32)
    for row_index, text in enumerate(texts):
        for word in words_of(text):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % HASHED_VECTOR_SIZE
            vectors[row_index, bucket] += 1.0
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-9)


def keyword_classification_answer(request: LLMRequest) -> str:
    """Pick the candidate whose text shares the most words with the product title, or 0."""
    user_text = request.messages[-1].content
    title_match = TITLE_LINE_PATTERN.search(user_text)
    title_words = words_of(title_match.group(1)) if title_match else set()
    best_number, best_overlap = 0, 0
    for number_text, path_text, description in CANDIDATE_LINE_PATTERN.findall(user_text):
        overlap = len(title_words & words_of(f"{path_text} {description}"))
        if overlap > best_overlap:
            best_number, best_overlap = int(number_text), overlap
    confidence = 0.9 if best_overlap >= 2 else 0.4
    return json.dumps({"category_number": best_number, "confidence": confidence, "reason": "keyword match", "alternative_number": 0})


def scripted_answer(request: LLMRequest) -> str:
    """Answer every prompt type used by Part 1 with valid, predictable JSON."""
    if request.purpose == "product_classification":
        return keyword_classification_answer(request)
    if request.purpose == "taxonomy_proposal_missing_category":
        return json.dumps({"name": "Pet Supplies", "description": "Products for pets such as dogs and cats.", "examples": ["dog leash"], "parent_number": 0, "rationale": "Many pet products."})
    if request.purpose == "taxonomy_proposal_too_broad":
        return json.dumps(
            {
                "new_child_categories": [
                    {"name": "Coffee Makers", "description": "Machines that brew coffee.", "examples": ["drip coffee maker"]},
                    {"name": "Air Fryers", "description": "Countertop convection fryers.", "examples": ["air fryer"]},
                ],
                "rationale": "Distinct groups.",
            }
        )
    if request.purpose == "taxonomy_proposal_overlapping_categories":
        return json.dumps({"action": "merge", "keep_number": 2, "first_new_description": "a", "second_new_description": "b", "rationale": "Same thing."})
    if request.purpose == "taxonomy_proposal_unclear_label":
        return json.dumps({"new_name": "Tableware", "new_description": "Plates, bowls, cups and cutlery used to serve and eat food.", "examples": ["dinner plate"], "rationale": "Clearer."})
    if request.purpose == "proposal_judge":
        return json.dumps({"score": 0.8, "reason": "Supported by evidence."})
    return "{}"


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Settings that point every writable path into a temporary folder and use the fake LLM."""
    settings = load_settings(PROJECT_ROOT / "configs" / "default.yaml")
    settings.artifacts_directory = tmp_path / "artifacts"
    settings.llm.provider = "fake"
    settings.llm.model_name = "fake-model"
    settings.llm.cache_path = tmp_path / "artifacts" / "llm_cache.sqlite"
    settings.llm.usage_ledger_path = tmp_path / "artifacts" / "llm_usage.jsonl"
    settings.taxonomy.store_directory = tmp_path / "artifacts" / "taxonomy_store"
    settings.taxonomy.seed_taxonomy_path = PROJECT_ROOT / "data" / "sample" / "taxonomy" / "seed_taxonomy.json"
    settings.classifier.labeled_products_path = PROJECT_ROOT / "data" / "sample" / "products" / "labeled_products.jsonl"
    settings.improvement.change_set_directory = tmp_path / "artifacts" / "change_sets"
    return settings


@pytest.fixture
def prompts_directory() -> Path:
    """The real versioned prompt templates."""
    return PROJECT_ROOT / "prompts"


@pytest.fixture
def scripted_llm_client() -> LLMClient:
    """An LLM client backed by the scripted fake provider (no cache)."""
    return LLMClient(FakeProvider(responder=scripted_answer), max_retries=0, requests_per_minute=100_000)


@pytest.fixture
def seed_taxonomy_copy(tmp_path: Path) -> Path:
    """A private copy of the seed taxonomy file."""
    destination = tmp_path / "seed_taxonomy.json"
    shutil.copy(PROJECT_ROOT / "data" / "sample" / "taxonomy" / "seed_taxonomy.json", destination)
    return destination


TINY_ENCODER_WORDS = (
    "context it is morning afternoon evening night late on a monday tuesday wednesday thursday friday saturday sunday "
    "and the member using tv mobile laptop tablet recent activity titles title rated in past days day last ago most newest first "
    "of liked did not like thought was okay earlier history more genres were mostly task recommend this likely to watch enjoy next "
    "new has watched anything yet action comedy drama horror romance sci fi animation documentary midnight river echo signal garden "
    "storm harbor lantern orbit paper summit velvet item"
)


@pytest.fixture(scope="session")
def tiny_text_encoder_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny randomly initialized BERT saved locally, so recommender tests run offline and fast."""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    model_directory = tmp_path_factory.mktemp("tiny_text_encoder")
    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocabulary_words = special_tokens + sorted(set(TINY_ENCODER_WORDS.split())) + [str(digit) for digit in range(10)] + list("-:,.()[]")
    vocabulary_path = model_directory / "vocab.txt"
    vocabulary_path.write_text("\n".join(vocabulary_words) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocabulary_path), do_lower_case=True)
    tokenizer.save_pretrained(model_directory)
    torch_seed = 0
    import torch

    torch.manual_seed(torch_seed)
    config = BertConfig(vocab_size=len(vocabulary_words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, max_position_embeddings=512)
    BertModel(config).save_pretrained(model_directory)
    return model_directory


@pytest.fixture
def recommender_test_settings(test_settings: Settings, tiny_text_encoder_directory: Path, tmp_path: Path) -> Settings:
    """Settings for Part 2 tests: sample data, tiny encoder, temporary outputs."""
    recommender_settings = test_settings.recommender
    recommender_settings.ratings_path = PROJECT_ROOT / "data" / "sample" / "movielens" / "ratings.csv"
    recommender_settings.movies_path = PROJECT_ROOT / "data" / "sample" / "movielens" / "movies.csv"
    recommender_settings.template_path = PROJECT_ROOT / "prompts" / "user_history_text" / "v1.yaml"
    recommender_settings.text_encoder_model_name = str(tiny_text_encoder_directory)
    recommender_settings.max_text_tokens = 128
    recommender_settings.epochs = 2
    recommender_settings.checkpoint_directory = tmp_path / "artifacts" / "checkpoints"
    recommender_settings.feature_cache_directory = tmp_path / "artifacts" / "encoded_text_cache"
    recommender_settings.mlflow_tracking_uri = f"sqlite:///{tmp_path / 'artifacts' / 'mlflow.db'}"
    recommender_settings.baseline_candidate_count = 40
    return test_settings
