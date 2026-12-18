"""Input and output schemas for product classification."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, HttpUrl, field_validator

PRODUCT_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"


class ProductInput(BaseModel):
    """A product to classify. Hard size limits protect the service; softer limits are applied when building the prompt."""

    product_id: str = Field(pattern=PRODUCT_ID_PATTERN)
    title: str = Field(min_length=1, max_length=1000)
    description: str = Field(default="", max_length=20_000)
    attributes: dict[str, str] = Field(default_factory=dict)
    image_url: HttpUrl | None = None
    image_text: str | None = Field(default=None, max_length=2000, description="Caption, alt text or OCR text for the product image.")

    @field_validator("attributes")
    @classmethod
    def limit_attribute_count(cls, attributes: dict[str, str]) -> dict[str, str]:
        """Reject products with an unreasonable number of attributes."""
        if len(attributes) > 100:
            raise ValueError("A product may have at most 100 attributes.")
        for attribute_name, attribute_value in attributes.items():
            if len(attribute_name) > 100 or len(attribute_value) > 1000:
                raise ValueError(f"Attribute '{attribute_name[:40]}' is too long.")
        return attributes


class LabeledProduct(ProductInput):
    """A product with a ground-truth label, used for evaluation and the sample data."""

    expected_category_id: str | None = Field(default=None, description="Correct category in the seed taxonomy, or None if no category fits.")
    reference_category_name: str | None = Field(default=None, description="Human-readable name of the true product type, also set for products with no fitting category.")


class ClassificationStatus(StrEnum):
    """Outcome of a classification call."""

    CLASSIFIED = "classified"
    NO_MATCHING_CATEGORY = "no_matching_category"
    FALLBACK = "fallback"


class ModelClassificationAnswer(BaseModel):
    """The JSON object the LLM must return. Numbers refer to the numbered candidate list; 0 means none."""

    category_number: int = Field(ge=0, le=1000)
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=600)
    alternative_number: int | None = Field(default=None, ge=0, le=1000)


class ClassificationResult(BaseModel):
    """The validated classification returned to callers."""

    product_id: str
    status: ClassificationStatus
    category_id: str | None
    category_path: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    confidence_source: str = Field(default="stated", description="'token_probability', 'stated', or 'fallback'.")
    model_stated_confidence: float | None = Field(default=None, ge=0, le=1, description="The confidence the model wrote in its answer, kept for comparison.")
    reason: str
    alternative_category_id: str | None = None
    taxonomy_version_number: int
    prompt_version: str
    model_name: str
    candidate_category_ids: list[str] = Field(default_factory=list)
    prompt_injection_suspected: bool = False


class ClassifiedProduct(BaseModel):
    """A product together with its classification, as stored for later analysis."""

    product: LabeledProduct
    result: ClassificationResult
