"""Typed application configuration.

Values come from a YAML file (``configs/default.yaml`` unless ``CATALOG_ML_CONFIG``
points elsewhere) and can be overridden by environment variables such as
``CATALOG_ML_LLM__MODEL_NAME``. Secrets (API keys) are only ever read from the
environment or a local ``.env`` file, never from the YAML file in the repository.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
CONFIG_PATH_ENVIRONMENT_VARIABLE = "CATALOG_ML_CONFIG"

LLMProviderName = Literal["openai_compatible", "anthropic", "transformers_local", "fake"]


class LLMSettings(BaseModel):
    """Settings for the provider-neutral LLM client."""

    provider: LLMProviderName = "fake"
    model_name: str = "fake-model"
    base_url: str | None = None
    api_key: SecretStr | None = None
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    requests_per_minute: int = Field(default=60, gt=0)
    max_output_tokens: int = Field(default=256, gt=0)
    temperature: float = Field(default=0.0, ge=0)
    cache_path: Path | None = Path("artifacts/llm_cache.sqlite")
    usage_ledger_path: Path | None = Path("artifacts/llm_usage.jsonl")
    cost_per_million_input_tokens: float = Field(default=0.0, ge=0)
    cost_per_million_output_tokens: float = Field(default=0.0, ge=0)
    local_device: str = "cpu"
    local_torch_threads: int | None = None


class ClassifierSettings(BaseModel):
    """Settings for the product classifier."""

    prompt_name: str = "product_classification"
    prompt_version: str = "v1"
    candidate_category_count: int = Field(default=8, gt=0)
    retrieval_encoder_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    labeled_products_path: Path = Path("data/sample/products/labeled_products.jsonl")
    low_confidence_threshold: float = Field(default=0.5, ge=0, le=1)
    confidence_source: Literal["token_probability", "stated"] = Field(
        default="token_probability",
        description="token_probability: the model's probability for its chosen candidate number (falls back to the stated value when the provider gives no token probabilities). stated: the confidence the model writes in its JSON.",
    )
    max_title_characters: int = Field(default=300, gt=0)
    max_description_characters: int = Field(default=2000, gt=0)
    max_attribute_count: int = Field(default=30, gt=0)
    max_attribute_value_characters: int = Field(default=200, gt=0)


class TaxonomySettings(BaseModel):
    """Settings for the versioned taxonomy store."""

    store_directory: Path = Path("artifacts/taxonomy_store")
    seed_taxonomy_path: Path = Path("data/sample/taxonomy/seed_taxonomy.json")


class ImprovementSettings(BaseModel):
    """Settings for the taxonomy improvement loop."""

    proposal_prompt_name: str = "taxonomy_proposal"
    proposal_prompt_version: str = "v1"
    judge_prompt_name: str = "proposal_judge"
    judge_prompt_version: str = "v1"
    judge_enabled: bool = True
    judge_minimum_score: float = Field(default=0.6, ge=0, le=1)
    low_confidence_threshold: float = Field(default=0.5, ge=0, le=1)
    minimum_cluster_size: int = Field(default=3, gt=1)
    cluster_distance_threshold: float = Field(default=0.6, gt=0, le=2)
    overlap_similarity_threshold: float = Field(default=0.35, ge=0, le=1)
    confusion_minimum_count: int = Field(default=2, gt=0)
    broad_category_minimum_products: int = Field(default=8, gt=1)
    broad_category_minimum_clusters: int = Field(default=3, gt=1)
    minimum_description_words: int = Field(default=6, gt=0)
    maximum_examples_per_finding: int = Field(default=5, gt=0)
    change_set_directory: Path = Path("artifacts/change_sets")


class RecommenderSettings(BaseModel):
    """Settings for the GenRec-style recommender and its baselines."""

    ratings_path: Path = Path("data/sample/movielens/ratings.csv")
    movies_path: Path = Path("data/sample/movielens/movies.csv")
    positive_rating_threshold: float = 4.0
    validation_fraction: float = Field(default=0.1, gt=0, lt=1)
    test_fraction: float = Field(default=0.1, gt=0, lt=1)
    minimum_history_length: int = Field(default=1, ge=1)
    max_examples_per_user: int = Field(default=20, gt=0)
    template_path: Path = Path("prompts/user_history_text/v1.yaml")
    recent_items_in_full: int = Field(default=10, gt=0)
    older_history_top_genres: int = Field(default=5, gt=0)
    text_encoder_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    text_encoder_pooling: Literal["mean", "last_token", "first_token"] = "mean"
    max_text_tokens: int = Field(default=256, gt=8)
    fine_tune_text_encoder: bool = False
    initialize_item_embeddings_from_text: bool = True
    loss_name: Literal["full_softmax", "sampled_softmax"] = "full_softmax"
    sampled_negative_count: int = Field(default=256, gt=0)
    rating_weighted_loss: bool = True
    learning_rate: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    epochs: int = Field(default=5, gt=0)
    batch_size: int = Field(default=64, gt=0)
    early_stopping_patience: int = Field(default=2, ge=0)
    checkpoint_directory: Path = Path("artifacts/recommender/checkpoints")
    feature_cache_directory: Path = Path("artifacts/recommender/encoded_text_cache")
    mlflow_tracking_uri: str = "sqlite:///artifacts/mlflow.db"
    mlflow_experiment_name: str = "genrec"
    evaluation_cutoffs: list[int] = Field(default_factory=lambda: [10, 20])
    top_n: int = Field(default=10, gt=0)
    inference_cache_size: int = Field(default=1024, ge=0)
    cold_start_user_max_history: int = Field(default=3, ge=1)
    baseline_candidate_count: int = Field(default=200, gt=0)


class APISettings(BaseModel):
    """Settings for the HTTP API."""

    max_request_bytes: int = Field(default=64_000, gt=0)
    max_batch_size: int = Field(default=32, gt=0)
    recommender_checkpoint_path: Path | None = None


class Settings(BaseSettings):
    """Root settings object for the whole application."""

    model_config = SettingsConfigDict(
        env_prefix="CATALOG_ML_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    random_seed: int = 42
    log_level: str = "INFO"
    artifacts_directory: Path = Path("artifacts")
    llm: LLMSettings = Field(default_factory=LLMSettings)
    classifier: ClassifierSettings = Field(default_factory=ClassifierSettings)
    taxonomy: TaxonomySettings = Field(default_factory=TaxonomySettings)
    improvement: ImprovementSettings = Field(default_factory=ImprovementSettings)
    recommender: RecommenderSettings = Field(default_factory=RecommenderSettings)
    api: APISettings = Field(default_factory=APISettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Let environment variables override values that came from the YAML file."""
        return env_settings, dotenv_settings, init_settings, file_secret_settings


def read_yaml_config(config_path: Path) -> dict[str, Any]:
    """Read a YAML config file and return its contents as a dictionary."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as config_file:
        loaded_values = yaml.safe_load(config_file) or {}
    if not isinstance(loaded_values, dict):
        raise ValueError(f"Config file {config_path} must contain a mapping at the top level.")
    return loaded_values


def load_settings(config_path: Path | None = None) -> Settings:
    """Load settings from a YAML file, with environment variable overrides."""
    resolved_path = config_path or Path(os.environ.get(CONFIG_PATH_ENVIRONMENT_VARIABLE, DEFAULT_CONFIG_PATH))
    yaml_values = read_yaml_config(resolved_path) if resolved_path.exists() else {}
    return Settings(**yaml_values)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, loading them once."""
    return load_settings()
