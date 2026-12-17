"""Request and response bodies for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from catalog_ml.classifier.schemas import ClassificationResult, ProductInput
from catalog_ml.recommender.inference import RecommendationRequest, RecommendationResponse

MAXIMUM_BATCH_SIZE = 100
REVIEWER_NAME_PATTERN = r"^[A-Za-z0-9_.@ -]{1,80}$"


class HealthResponse(BaseModel):
    """Service status."""

    status: str
    active_taxonomy_version: int | None
    recommender_loaded: bool


class ClassifyRequest(BaseModel):
    """One or more products to classify."""

    products: list[ProductInput] = Field(min_length=1, max_length=MAXIMUM_BATCH_SIZE)


class ClassifyResponse(BaseModel):
    """Classification results, in request order."""

    results: list[ClassificationResult]


class ReviewDecision(BaseModel):
    """A reviewer's decision on one proposal."""

    approve: bool
    reviewer: str = Field(pattern=REVIEWER_NAME_PATTERN)
    note: str | None = Field(default=None, max_length=1000)


class ApplyChangeSetRequest(BaseModel):
    """Who is releasing the change set."""

    reviewer: str = Field(pattern=REVIEWER_NAME_PATTERN)


class RollbackRequest(BaseModel):
    """Which version to restore, by whom, and why."""

    target_version_number: int = Field(ge=1)
    reviewer: str = Field(pattern=REVIEWER_NAME_PATTERN)
    reason: str = Field(min_length=1, max_length=1000)


class RecommendBatchRequest(BaseModel):
    """One or more recommendation requests, served in one batch."""

    requests: list[RecommendationRequest] = Field(min_length=1, max_length=MAXIMUM_BATCH_SIZE)


class RecommendBatchResponse(BaseModel):
    """Responses in request order."""

    responses: list[RecommendationResponse]
