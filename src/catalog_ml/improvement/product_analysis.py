"""Product-driven analysis: find taxonomy problems from the classifier's results.

This mirrors the "product-driven analysis" step in Shopify's write-up. It uses
only the classifier output, never the evaluation labels:

* missing category: products the classifier could not place (no category,
  fallback, or low confidence) that cluster together;
* too broad: a category whose products form several distinct clusters;
* overlapping categories: pairs of categories the classifier often names as
  each other's runner-up.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from catalog_ml.classifier.schemas import ClassificationStatus, ClassifiedProduct
from catalog_ml.common.config import ImprovementSettings
from catalog_ml.improvement.findings import FindingType, ProductGroup, TaxonomyFinding
from catalog_ml.taxonomy.models import TaxonomyVersion

TextEncodingFunction = Callable[[list[str]], np.ndarray]


def product_text_for_clustering(classified_product: ClassifiedProduct) -> str:
    """Title plus description, used to cluster products."""
    return f"{classified_product.product.title}. {classified_product.product.description}"


def is_unplaced(classified_product: ClassifiedProduct, low_confidence_threshold: float) -> bool:
    """True when the classifier gave no category, fell back, or was not confident."""
    result = classified_product.result
    return result.status != ClassificationStatus.CLASSIFIED or result.confidence < low_confidence_threshold


def cluster_products(classified_products: list[ClassifiedProduct], encode_texts: TextEncodingFunction, distance_threshold: float) -> list[list[ClassifiedProduct]]:
    """Group similar products with average-linkage clustering on cosine distance, largest first."""
    if len(classified_products) < 2:
        return [classified_products] if classified_products else []
    embeddings = encode_texts([product_text_for_clustering(product) for product in classified_products])
    clustering = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=distance_threshold)
    cluster_labels = clustering.fit_predict(embeddings)
    clusters: dict[int, list[ClassifiedProduct]] = defaultdict(list)
    for product, cluster_label in zip(classified_products, cluster_labels):
        clusters[int(cluster_label)].append(product)
    return sorted(clusters.values(), key=lambda cluster: (-len(cluster), cluster[0].product.product_id))


def build_product_group(cluster: list[ClassifiedProduct], maximum_examples: int) -> ProductGroup:
    """Summarize a cluster as product IDs and a few example titles."""
    return ProductGroup(
        product_ids=[product.product.product_id for product in cluster],
        example_titles=[product.product.title for product in cluster[:maximum_examples]],
    )


def find_missing_categories(classified_products: list[ClassifiedProduct], encode_texts: TextEncodingFunction, settings: ImprovementSettings) -> list[TaxonomyFinding]:
    """Clusters of unplaced products suggest a category that does not exist yet."""
    unplaced_products = [product for product in classified_products if is_unplaced(product, settings.low_confidence_threshold)]
    findings: list[TaxonomyFinding] = []
    for cluster in cluster_products(unplaced_products, encode_texts, settings.cluster_distance_threshold):
        if len(cluster) < settings.minimum_cluster_size:
            continue
        product_group = build_product_group(cluster, settings.maximum_examples_per_finding)
        findings.append(
            TaxonomyFinding(
                finding_type=FindingType.MISSING_CATEGORY,
                summary=f"{len(cluster)} similar products could not be placed confidently in any category.",
                supporting_product_ids=product_group.product_ids,
                example_product_titles=product_group.example_titles,
                product_groups=[product_group],
                sources=["product"],
            )
        )
    return findings


def find_too_broad_categories(
    classified_products: list[ClassifiedProduct], encode_texts: TextEncodingFunction, taxonomy_version: TaxonomyVersion, settings: ImprovementSettings
) -> list[TaxonomyFinding]:
    """A category whose products form several distinct clusters may need splitting."""
    products_by_category: dict[str, list[ClassifiedProduct]] = defaultdict(list)
    for product in classified_products:
        if product.result.status == ClassificationStatus.CLASSIFIED and product.result.category_id:
            products_by_category[product.result.category_id].append(product)
    findings: list[TaxonomyFinding] = []
    for category_id, category_products in sorted(products_by_category.items()):
        if len(category_products) < settings.broad_category_minimum_products:
            continue
        clusters = cluster_products(category_products, encode_texts, settings.cluster_distance_threshold)
        sizeable_clusters = [cluster for cluster in clusters if len(cluster) >= settings.minimum_cluster_size]
        if len(sizeable_clusters) < settings.broad_category_minimum_clusters:
            continue
        category = taxonomy_version.get_category(category_id)
        category_name = category.name if category else category_id
        product_groups = [build_product_group(cluster, settings.maximum_examples_per_finding) for cluster in sizeable_clusters]
        findings.append(
            TaxonomyFinding(
                finding_type=FindingType.TOO_BROAD,
                summary=f"'{category_name}' holds {len(category_products)} products that form {len(sizeable_clusters)} distinct groups.",
                category_ids=[category_id],
                supporting_product_ids=[product.product.product_id for product in category_products],
                example_product_titles=[group.example_titles[0] for group in product_groups],
                product_groups=product_groups,
                sources=["product"],
            )
        )
    return findings


def find_confused_category_pairs(classified_products: list[ClassifiedProduct], taxonomy_version: TaxonomyVersion, settings: ImprovementSettings) -> list[TaxonomyFinding]:
    """Pairs of sibling categories that the classifier often names as each other's runner-up."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_products: dict[tuple[str, str], list[ClassifiedProduct]] = defaultdict(list)
    for product in classified_products:
        chosen_id, runner_up_id = product.result.category_id, product.result.alternative_category_id
        if not chosen_id or not runner_up_id:
            continue
        chosen_category, runner_up_category = taxonomy_version.get_category(chosen_id), taxonomy_version.get_category(runner_up_id)
        if not chosen_category or not runner_up_category or chosen_category.parent_id != runner_up_category.parent_id:
            continue
        pair_key = tuple(sorted([chosen_id, runner_up_id]))
        pair_counts[pair_key] += 1
        pair_products[pair_key].append(product)
    findings: list[TaxonomyFinding] = []
    for pair_key, confusion_count in sorted(pair_counts.items()):
        both_directions_seen = {product.result.category_id for product in pair_products[pair_key]} == set(pair_key)
        if confusion_count < settings.confusion_minimum_count or not both_directions_seen:
            continue
        first_name, second_name = (taxonomy_version.get_category(category_id).name for category_id in pair_key)
        findings.append(
            TaxonomyFinding(
                finding_type=FindingType.OVERLAPPING_CATEGORIES,
                summary=f"The classifier hesitated between '{first_name}' and '{second_name}' for {confusion_count} products, choosing each of them at least once.",
                category_ids=list(pair_key),
                supporting_product_ids=[product.product.product_id for product in pair_products[pair_key]],
                example_product_titles=[product.product.title for product in pair_products[pair_key][: settings.maximum_examples_per_finding]],
                sources=["product"],
            )
        )
    return findings


def run_product_analysis(
    classified_products: list[ClassifiedProduct], encode_texts: TextEncodingFunction, taxonomy_version: TaxonomyVersion, settings: ImprovementSettings
) -> list[TaxonomyFinding]:
    """Run every product-driven check."""
    return [
        *find_missing_categories(classified_products, encode_texts, settings),
        *find_too_broad_categories(classified_products, encode_texts, taxonomy_version, settings),
        *find_confused_category_pairs(classified_products, taxonomy_version, settings),
    ]
