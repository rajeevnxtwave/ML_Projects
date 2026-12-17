"""Findings: taxonomy problems detected by the analyzers, with their evidence."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class FindingType(StrEnum):
    """Kinds of taxonomy problems the analyzers look for."""

    MISSING_CATEGORY = "missing_category"
    TOO_BROAD = "too_broad"
    OVERLAPPING_CATEGORIES = "overlapping_categories"
    UNCLEAR_LABEL = "unclear_label"


class ProductGroup(BaseModel):
    """A cluster of similar products used as evidence."""

    product_ids: list[str]
    example_titles: list[str]


class TaxonomyFinding(BaseModel):
    """One detected problem, with the categories and products that show it."""

    finding_type: FindingType
    summary: str
    category_ids: list[str] = Field(default_factory=list)
    supporting_product_ids: list[str] = Field(default_factory=list)
    example_product_titles: list[str] = Field(default_factory=list)
    product_groups: list[ProductGroup] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list, description="Which analyzers reported this finding: 'structural' and/or 'product'.")

    def merge_key(self) -> tuple[str, tuple[str, ...]]:
        """Findings with the same type and categories describe the same problem.

        Missing-category findings have no category, so each product cluster is its own problem.
        """
        if not self.category_ids:
            return self.finding_type.value, tuple(sorted(self.supporting_product_ids))
        return self.finding_type.value, tuple(sorted(self.category_ids))


def synthesize_findings(structural_findings: list[TaxonomyFinding], product_findings: list[TaxonomyFinding], maximum_examples: int) -> list[TaxonomyFinding]:
    """Merge findings from both analyzers, combining evidence for the same problem."""
    merged_by_key: dict[tuple[str, tuple[str, ...]], TaxonomyFinding] = {}
    for finding in [*structural_findings, *product_findings]:
        key = finding.merge_key()
        if key not in merged_by_key:
            merged_by_key[key] = finding.model_copy(deep=True)
            continue
        existing = merged_by_key[key]
        existing.summary = f"{existing.summary} {finding.summary}"
        existing.supporting_product_ids = sorted(set(existing.supporting_product_ids) | set(finding.supporting_product_ids))
        existing.example_product_titles = list(dict.fromkeys(existing.example_product_titles + finding.example_product_titles))[:maximum_examples]
        existing.product_groups.extend(finding.product_groups)
        existing.sources = sorted(set(existing.sources) | set(finding.sources))
    return list(merged_by_key.values())
