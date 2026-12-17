"""Structural analysis: find problems by looking at the taxonomy alone.

This mirrors the "structural analysis" step in Shopify's write-up, scaled down
to simple, explainable checks: vague descriptions and sibling categories whose
descriptions say nearly the same thing.
"""

from __future__ import annotations

from itertools import combinations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from catalog_ml.common.config import ImprovementSettings
from catalog_ml.improvement.findings import FindingType, TaxonomyFinding
from catalog_ml.taxonomy.models import Category, TaxonomyVersion


def find_unclear_labels(taxonomy_version: TaxonomyVersion, settings: ImprovementSettings) -> list[TaxonomyFinding]:
    """Flag leaf categories whose description is too short or that have no examples."""
    findings: list[TaxonomyFinding] = []
    for category in taxonomy_version.leaf_categories():
        description_word_count = len(category.description.split())
        problems: list[str] = []
        if description_word_count < settings.minimum_description_words:
            problems.append(f"its description has only {description_word_count} words")
        if not category.examples:
            problems.append("it has no examples")
        if problems:
            findings.append(
                TaxonomyFinding(
                    finding_type=FindingType.UNCLEAR_LABEL,
                    summary=f"'{category.name}' is unclear because {' and '.join(problems)}.",
                    category_ids=[category.category_id],
                    sources=["structural"],
                )
            )
    return findings


def find_overlapping_siblings(taxonomy_version: TaxonomyVersion, settings: ImprovementSettings) -> list[TaxonomyFinding]:
    """Flag sibling leaf categories whose descriptions are very similar."""
    leaves = [leaf for leaf in taxonomy_version.leaf_categories() if leaf.description]
    if len(leaves) < 2:
        return []
    vectorizer = TfidfVectorizer(stop_words="english")
    similarity_matrix = cosine_similarity(vectorizer.fit_transform([leaf.description for leaf in leaves]))
    findings: list[TaxonomyFinding] = []
    for first_index, second_index in combinations(range(len(leaves)), 2):
        first_leaf, second_leaf = leaves[first_index], leaves[second_index]
        similarity = float(similarity_matrix[first_index, second_index])
        if first_leaf.parent_id != second_leaf.parent_id or similarity < settings.overlap_similarity_threshold:
            continue
        findings.append(build_overlap_finding(first_leaf, second_leaf, similarity))
    return findings


def build_overlap_finding(first_leaf: Category, second_leaf: Category, similarity: float) -> TaxonomyFinding:
    """Describe an overlap between two sibling categories."""
    return TaxonomyFinding(
        finding_type=FindingType.OVERLAPPING_CATEGORIES,
        summary=f"'{first_leaf.name}' and '{second_leaf.name}' have very similar descriptions (text similarity {similarity:.2f}).",
        category_ids=sorted([first_leaf.category_id, second_leaf.category_id]),
        sources=["structural"],
    )


def run_structural_analysis(taxonomy_version: TaxonomyVersion, settings: ImprovementSettings) -> list[TaxonomyFinding]:
    """Run every structural check."""
    return [*find_unclear_labels(taxonomy_version, settings), *find_overlapping_siblings(taxonomy_version, settings)]
