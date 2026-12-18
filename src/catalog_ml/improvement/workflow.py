"""End-to-end Part 1 workflow used by both the CLI and the API.

classify -> evaluate -> analyze & propose -> human review -> apply new version
-> re-classify affected products -> compare before/after -> (optionally) roll back.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from catalog_ml.classifier.product_classifier import ProductClassifier
from catalog_ml.classifier.schemas import ClassifiedProduct, ClassificationStatus, LabeledProduct
from catalog_ml.common.config import Settings
from catalog_ml.common.data_loading import load_jsonl_as_models, write_jsonl
from catalog_ml.common.llm import LLMClient, build_llm_client
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.common.prompts import PromptLibrary
from catalog_ml.evaluation.classification_metrics import ClassificationReport, LabeledPrediction, build_classification_report
from catalog_ml.evaluation.label_resolution import resolve_expected_labels
from catalog_ml.evaluation.reports import render_classification_report_markdown, render_reclassification_markdown, write_report_files
from catalog_ml.improvement.judge import ProposalJudge
from catalog_ml.improvement.pipeline import ImprovementRunResult, run_improvement_cycle
from catalog_ml.improvement.product_analysis import TextEncodingFunction
from catalog_ml.improvement.proposer import ChangeProposer
from catalog_ml.improvement.reclassification import ReclassificationComparison, compare_classifications, reclassify_affected_products
from catalog_ml.taxonomy.change_sets import ChangeSetRepository
from catalog_ml.taxonomy.models import ChangeSet, TaxonomyVersion
from catalog_ml.taxonomy.operations import OperationOutcome
from catalog_ml.taxonomy.store import TaxonomyStore

logger = get_logger(__name__)


class ApplyChangeSetResult(BaseModel):
    """Everything produced by applying a reviewed change set."""

    new_version_number: int
    operation_summaries: list[str]
    comparison: ReclassificationComparison
    report_before: ClassificationReport | None
    report_after: ClassificationReport | None


class MissingClassificationsError(RuntimeError):
    """Raised when a step needs classification results that have not been produced yet."""


class TaxonomyWorkflow:
    """Wires together the store, classifier, improvement loop and evaluation."""

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMClient | None = None,
        encode_texts: TextEncodingFunction | None = None,
        prompt_library: PromptLibrary | None = None,
    ) -> None:
        self.settings = settings
        self.taxonomy_store = TaxonomyStore(settings.taxonomy.store_directory)
        self.change_set_repository = ChangeSetRepository(settings.improvement.change_set_directory)
        self.prompt_library = prompt_library or PromptLibrary()
        self.classifications_directory = settings.artifacts_directory / "classifications"
        self.reports_directory = settings.artifacts_directory / "reports" / "classification"
        self._llm_client = llm_client
        self._encode_texts = encode_texts
        self._classifiers_by_version: dict[int, ProductClassifier] = {}

    @property
    def llm_client(self) -> LLMClient:
        """The LLM client, created on first use."""
        if self._llm_client is None:
            self._llm_client = build_llm_client(self.settings.llm)
        return self._llm_client

    @property
    def encode_texts(self) -> TextEncodingFunction:
        """The sentence encoder used for shortlisting and clustering, loaded on first use."""
        if self._encode_texts is None:
            from catalog_ml.common.text_embedding import SentenceEncoder

            self._encode_texts = SentenceEncoder(self.settings.classifier.retrieval_encoder_model_name).encode
        return self._encode_texts

    def initialize_taxonomy(self) -> TaxonomyVersion:
        """Create version 1 from the seed file if the store is empty."""
        return self.taxonomy_store.initialize_from_seed(self.settings.taxonomy.seed_taxonomy_path)

    def classifier_for_version(self, version_number: int | None = None) -> ProductClassifier:
        """Return a classifier for a version (the active one by default)."""
        resolved_number = version_number or self.taxonomy_store.active_version_number()
        if resolved_number not in self._classifiers_by_version:
            self._classifiers_by_version[resolved_number] = ProductClassifier(
                taxonomy_version=self.taxonomy_store.load_version(resolved_number),
                llm_client=self.llm_client,
                classifier_settings=self.settings.classifier,
                llm_settings=self.settings.llm,
                prompt_library=self.prompt_library,
                encode_texts=self.encode_texts,
            )
        return self._classifiers_by_version[resolved_number]

    def load_labeled_products(self) -> list[LabeledProduct]:
        """Load the labelled product sample."""
        return load_jsonl_as_models(self.settings.classifier.labeled_products_path, LabeledProduct)

    def classifications_path(self, version_number: int) -> Path:
        """Where the classification results for a version are stored."""
        return self.classifications_directory / f"v{version_number:04d}.jsonl"

    def classify_labeled_products(self, version_number: int | None = None) -> list[ClassifiedProduct]:
        """Classify the whole labelled sample with a version (the active one by default) and save the results."""
        classifier = self.classifier_for_version(version_number)
        products = self.load_labeled_products()
        classified_products: list[ClassifiedProduct] = []
        for product_number, product in enumerate(products, start=1):
            classified_products.append(ClassifiedProduct(product=product, result=classifier.classify(product)))
            if product_number % 10 == 0:
                logger.info("Classified %d/%d products", product_number, len(products))
        write_jsonl(self.classifications_path(classifier.taxonomy_version.version_number), classified_products)
        return classified_products

    def load_classifications(self, version_number: int) -> list[ClassifiedProduct]:
        """Load saved classification results for a version."""
        results_path = self.classifications_path(version_number)
        if not results_path.exists():
            raise MissingClassificationsError(f"No classification results for version {version_number}. Run classification first.")
        return load_jsonl_as_models(results_path, ClassifiedProduct)

    def change_sets_in_lineage(self, version_number: int) -> list[ChangeSet]:
        """Applied change sets that led to a version, oldest first."""
        lineage: list[ChangeSet] = []
        current_version = self.taxonomy_store.load_version(version_number)
        while current_version.created_from_change_set_id:
            change_set = self.change_set_repository.load(current_version.created_from_change_set_id)
            lineage.append(change_set)
            current_version = self.taxonomy_store.load_version(change_set.base_version_number)
        return list(reversed(lineage))

    def evaluate_version(self, version_number: int | None = None) -> ClassificationReport:
        """Score saved classifications of a version against the (carried-forward) labels and write the report."""
        resolved_number = version_number or self.taxonomy_store.active_version_number()
        taxonomy_version = self.taxonomy_store.load_version(resolved_number)
        classified_products = self.load_classifications(resolved_number)
        expected_labels = resolve_expected_labels([classified.product for classified in classified_products], self.change_sets_in_lineage(resolved_number))
        predictions = [
            LabeledPrediction(
                product_id=classified.product.product_id,
                expected_category_id=expected_labels[classified.product.product_id],
                predicted_category_id=classified.result.category_id,
                confidence=classified.result.confidence,
                model_stated_confidence=None if classified.result.status == ClassificationStatus.FALLBACK else classified.result.model_stated_confidence,
                is_fallback=classified.result.status == ClassificationStatus.FALLBACK,
            )
            for classified in classified_products
        ]
        seed_category_ids = {category.category_id for category in self.taxonomy_store.load_version(1).categories}
        report = build_classification_report(predictions, taxonomy_version, seed_category_ids)
        write_report_files(report, render_classification_report_markdown(report, self.llm_client.provider.model_name), self.reports_directory, f"v{resolved_number:04d}")
        return report

    def run_improvement(self) -> ImprovementRunResult:
        """Analyze the active version's classifications and save a pending change set."""
        taxonomy_version = self.taxonomy_store.load_active_version()
        classified_products = self.load_classifications(taxonomy_version.version_number)
        proposer = ChangeProposer(self.llm_client, self.prompt_library, self.settings.improvement, self.settings.llm)
        judge = ProposalJudge(self.llm_client, self.prompt_library, self.settings.improvement, self.settings.llm)
        return run_improvement_cycle(
            classified_products, taxonomy_version, self.encode_texts, proposer, judge, self.change_set_repository, self.settings.improvement
        )

    def apply_change_set(self, change_set_id: str, reviewer: str) -> ApplyChangeSetResult:
        """Apply approved proposals, re-classify affected products, and compare before and after."""
        change_set = self.change_set_repository.load(change_set_id)
        version_before = self.taxonomy_store.load_version(change_set.base_version_number)
        previous_results = self.load_classifications(version_before.version_number)
        new_version, outcomes = self.change_set_repository.apply_approved(change_set_id, self.taxonomy_store, reviewer)
        applied_change_set = self.change_set_repository.load(change_set_id)
        new_results, reclassified_ids = reclassify_affected_products(
            previous_results, self.classifier_for_version(new_version.version_number), applied_change_set, self.settings.improvement.low_confidence_threshold
        )
        write_jsonl(self.classifications_path(new_version.version_number), new_results)
        comparison = compare_classifications(previous_results, new_results, reclassified_ids, version_before, new_version)
        write_report_files(
            comparison,
            render_reclassification_markdown(comparison),
            self.reports_directory,
            f"reclassification_v{version_before.version_number:04d}_to_v{new_version.version_number:04d}",
        )
        return ApplyChangeSetResult(
            new_version_number=new_version.version_number,
            operation_summaries=summarize_outcomes(outcomes),
            comparison=comparison,
            report_before=self.evaluate_version(version_before.version_number),
            report_after=self.evaluate_version(new_version.version_number),
        )

    def rollback(self, target_version_number: int, actor: str, reason: str) -> TaxonomyVersion:
        """Make an earlier version active again."""
        rolled_back_version = self.taxonomy_store.rollback_to_version(target_version_number, actor, reason)
        self._classifiers_by_version.pop(target_version_number, None)
        return rolled_back_version


def summarize_outcomes(outcomes: list[OperationOutcome]) -> list[str]:
    """One line per applied operation."""
    return [outcome.summary for outcome in outcomes]
