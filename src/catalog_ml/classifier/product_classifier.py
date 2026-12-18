"""LLM product classifier with schema-validated output and a safe fallback."""

from __future__ import annotations

from catalog_ml.classifier.candidate_retrieval import CategoryCandidateRetriever, TextEncodingFunction
from catalog_ml.classifier.schemas import ClassificationResult, ClassificationStatus, ModelClassificationAnswer, ProductInput
from catalog_ml.common.config import ClassifierSettings, LLMSettings
from catalog_ml.common.llm import LLMClient, LLMError, LLMRequest, LLMResponse, probability_of_json_number_field
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.common.prompts import PromptLibrary
from catalog_ml.common.text_safety import (
    UNTRUSTED_DATA_END_MARKER,
    UNTRUSTED_DATA_START_MARKER,
    looks_like_prompt_injection,
    sanitize_untrusted_text,
)
from catalog_ml.taxonomy.models import Category, TaxonomyVersion

logger = get_logger(__name__)


class SanitizedProductText:
    """Cleaned, length-limited product fields ready to be put into a prompt."""

    def __init__(self, product: ProductInput, settings: ClassifierSettings) -> None:
        self.title = sanitize_untrusted_text(product.title, settings.max_title_characters)
        self.description = sanitize_untrusted_text(product.description, settings.max_description_characters)
        limited_attributes = sorted(product.attributes.items())[: settings.max_attribute_count]
        self.attributes = "; ".join(
            f"{sanitize_untrusted_text(name, 60)}: {sanitize_untrusted_text(value, settings.max_attribute_value_characters)}"
            for name, value in limited_attributes
        )
        self.image_text = sanitize_untrusted_text(product.image_text or "", settings.max_description_characters)

    def combined_text(self) -> str:
        """Return all fields as one string, used for retrieval and injection checks."""
        return " ".join(part for part in (self.title, self.description, self.attributes, self.image_text) if part)


class ProductClassifier:
    """Classifies products into the categories of one taxonomy version."""

    def __init__(
        self,
        taxonomy_version: TaxonomyVersion,
        llm_client: LLMClient,
        classifier_settings: ClassifierSettings,
        llm_settings: LLMSettings,
        prompt_library: PromptLibrary,
        encode_texts: TextEncodingFunction | None = None,
    ) -> None:
        self.taxonomy_version = taxonomy_version
        self.llm_client = llm_client
        self.classifier_settings = classifier_settings
        self.llm_settings = llm_settings
        self.prompt_library = prompt_library
        self.candidate_retriever = CategoryCandidateRetriever(taxonomy_version, encode_texts)

    def classify(self, product: ProductInput) -> ClassificationResult:
        """Return the best category for one product, or a safe fallback if the LLM fails."""
        sanitized_text = SanitizedProductText(product, self.classifier_settings)
        injection_suspected = looks_like_prompt_injection(sanitized_text.combined_text())
        if injection_suspected:
            logger.warning("Product %s contains text that looks like instructions to the model", product.product_id)
        candidates = self.candidate_retriever.top_candidates(sanitized_text.combined_text(), self.classifier_settings.candidate_category_count)
        candidate_ids = [candidate.category_id for candidate in candidates]
        request = self._build_request(sanitized_text, candidates)
        try:
            answer, response = self.llm_client.complete_json_with_response(request, ModelClassificationAnswer)
        except LLMError as error:
            logger.warning("Classification of %s fell back: %s", product.product_id, error)
            return self._fallback_result(product.product_id, candidate_ids, injection_suspected, f"Model call failed: {error}")
        confidence, confidence_source = self._choose_confidence(answer, response, request.assistant_prefix)
        return self._build_result_from_answer(product.product_id, answer, candidate_ids, injection_suspected, confidence, confidence_source)

    def _choose_confidence(self, answer: ModelClassificationAnswer, response: LLMResponse, assistant_prefix: str | None) -> tuple[float, str]:
        """Use the model's token probability for its chosen number when configured and available."""
        if self.classifier_settings.confidence_source == "token_probability":
            token_probability = probability_of_json_number_field(response, "category_number", assistant_prefix)
            if token_probability is not None:
                return min(1.0, max(0.0, token_probability)), "token_probability"
        return answer.confidence, "stated"

    def classify_many(self, products: list[ProductInput]) -> list[ClassificationResult]:
        """Classify several products, one at a time (responses are cached)."""
        return [self.classify(product) for product in products]

    def _build_request(self, sanitized_text: SanitizedProductText, candidates: list[Category]) -> LLMRequest:
        """Render the versioned prompt for one product."""
        candidate_rows = [
            {
                "number": candidate_number,
                "path_text": self.taxonomy_version.path_text(candidate.category_id),
                "description": candidate.description or "(no description)",
            }
            for candidate_number, candidate in enumerate(candidates, start=1)
        ]
        rendered_prompt = self.prompt_library.render(
            self.classifier_settings.prompt_name,
            self.classifier_settings.prompt_version,
            {
                "candidates": candidate_rows,
                "product_title": sanitized_text.title,
                "product_description": sanitized_text.description or "(none)",
                "product_attributes": sanitized_text.attributes,
                "image_text": sanitized_text.image_text,
                "data_start_marker": UNTRUSTED_DATA_START_MARKER,
                "data_end_marker": UNTRUSTED_DATA_END_MARKER,
            },
        )
        return LLMRequest(
            messages=rendered_prompt.messages,
            assistant_prefix=rendered_prompt.assistant_prefix,
            max_output_tokens=self.llm_settings.max_output_tokens,
            temperature=self.llm_settings.temperature,
            purpose="product_classification",
            return_token_log_probabilities=self.classifier_settings.confidence_source == "token_probability",
        )

    def _build_result_from_answer(
        self,
        product_id: str,
        answer: ModelClassificationAnswer,
        candidate_ids: list[str],
        injection_suspected: bool,
        confidence: float,
        confidence_source: str,
    ) -> ClassificationResult:
        """Map the model's candidate numbers back to category IDs and build the result."""
        if answer.category_number > len(candidate_ids):
            return self._fallback_result(product_id, candidate_ids, injection_suspected, f"Model chose candidate {answer.category_number}, which is not in the list.")
        chosen_category_id = candidate_number_to_id(answer.category_number, candidate_ids)
        alternative_category_id = candidate_number_to_id(answer.alternative_number or 0, candidate_ids)
        if alternative_category_id == chosen_category_id:
            alternative_category_id = None
        return ClassificationResult(
            product_id=product_id,
            status=ClassificationStatus.CLASSIFIED if chosen_category_id else ClassificationStatus.NO_MATCHING_CATEGORY,
            category_id=chosen_category_id,
            category_path=self.taxonomy_version.path_names(chosen_category_id) if chosen_category_id else [],
            confidence=confidence,
            confidence_source=confidence_source,
            model_stated_confidence=answer.confidence,
            reason=answer.reason,
            alternative_category_id=alternative_category_id,
            taxonomy_version_number=self.taxonomy_version.version_number,
            prompt_version=self.classifier_settings.prompt_version,
            model_name=self.llm_client.provider.model_name,
            candidate_category_ids=candidate_ids,
            prompt_injection_suspected=injection_suspected,
        )

    def _fallback_result(self, product_id: str, candidate_ids: list[str], injection_suspected: bool, reason: str) -> ClassificationResult:
        """Return a safe 'not classified' result with zero confidence."""
        return ClassificationResult(
            product_id=product_id,
            status=ClassificationStatus.FALLBACK,
            category_id=None,
            confidence=0.0,
            confidence_source="fallback",
            reason=reason[:600],
            taxonomy_version_number=self.taxonomy_version.version_number,
            prompt_version=self.classifier_settings.prompt_version,
            model_name=self.llm_client.provider.model_name,
            candidate_category_ids=candidate_ids,
            prompt_injection_suspected=injection_suspected,
        )


def candidate_number_to_id(candidate_number: int, candidate_ids: list[str]) -> str | None:
    """Turn a 1-based candidate number into a category ID; 0 or out-of-range means no category."""
    if 1 <= candidate_number <= len(candidate_ids):
        return candidate_ids[candidate_number - 1]
    return None
