"""Data models for the versioned taxonomy and for proposed changes to it."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

CATEGORY_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"
CategoryId = Annotated[str, Field(pattern=CATEGORY_ID_PATTERN)]


def current_utc_timestamp() -> str:
    """Return the current time as an ISO 8601 UTC string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class Category(BaseModel):
    """One node in the taxonomy tree."""

    category_id: CategoryId
    name: str = Field(min_length=1, max_length=120)
    parent_id: CategoryId | None = None
    description: str = Field(default="", max_length=1000)
    examples: list[str] = Field(default_factory=list, max_length=20)


class TaxonomyVersion(BaseModel):
    """A complete, immutable snapshot of the taxonomy."""

    version_number: int = Field(ge=1)
    created_at: str = Field(default_factory=current_utc_timestamp)
    created_from_change_set_id: str | None = None
    note: str = ""
    categories: list[Category]

    @model_validator(mode="after")
    def check_tree_is_valid(self) -> TaxonomyVersion:
        """Reject duplicate IDs, unknown parents and cycles."""
        validate_category_tree(self.categories)
        return self

    def category_by_id(self) -> dict[str, Category]:
        """Return a lookup from category ID to category."""
        return {category.category_id: category for category in self.categories}

    def get_category(self, category_id: str) -> Category | None:
        """Return one category, or ``None`` when the ID is unknown."""
        return self.category_by_id().get(category_id)

    def child_ids(self, category_id: str) -> list[str]:
        """Return the IDs of the direct children of a category."""
        return [category.category_id for category in self.categories if category.parent_id == category_id]

    def leaf_categories(self) -> list[Category]:
        """Return categories that have no children."""
        parent_ids = {category.parent_id for category in self.categories if category.parent_id}
        return [category for category in self.categories if category.category_id not in parent_ids]

    def ancestor_path(self, category_id: str) -> list[Category]:
        """Return the categories from the root down to (and including) ``category_id``."""
        lookup = self.category_by_id()
        path: list[Category] = []
        current_category = lookup.get(category_id)
        while current_category is not None:
            path.append(current_category)
            current_category = lookup.get(current_category.parent_id) if current_category.parent_id else None
        return list(reversed(path))

    def path_names(self, category_id: str) -> list[str]:
        """Return the category names from the root down to ``category_id``."""
        return [category.name for category in self.ancestor_path(category_id)]

    def path_text(self, category_id: str) -> str:
        """Return the category path as 'Root > Child > Leaf'."""
        return " > ".join(self.path_names(category_id))


def validate_category_tree(categories: list[Category]) -> None:
    """Raise ``ValueError`` if the categories do not form a valid forest."""
    seen_ids: set[str] = set()
    for category in categories:
        if category.category_id in seen_ids:
            raise ValueError(f"Duplicate category_id: {category.category_id}")
        seen_ids.add(category.category_id)
    parent_lookup = {category.category_id: category.parent_id for category in categories}
    for category in categories:
        if category.parent_id is not None and category.parent_id not in parent_lookup:
            raise ValueError(f"Category {category.category_id} has unknown parent {category.parent_id}")
    for category in categories:
        visited_ids: set[str] = set()
        current_id: str | None = category.category_id
        while current_id is not None:
            if current_id in visited_ids:
                raise ValueError(f"Cycle detected at category {category.category_id}")
            visited_ids.add(current_id)
            current_id = parent_lookup[current_id]


class NewCategoryDraft(BaseModel):
    """A category that a proposal wants to create (its ID is assigned when applied)."""

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=1000)
    examples: list[str] = Field(default_factory=list, max_length=20)


class AddCategoryOperation(BaseModel):
    """Add a new category under an existing parent (or as a new root)."""

    operation: Literal["add"] = "add"
    parent_id: CategoryId | None
    new_category: NewCategoryDraft


class MergeCategoriesOperation(BaseModel):
    """Merge one or more source categories into a target category."""

    operation: Literal["merge"] = "merge"
    source_category_ids: list[CategoryId] = Field(min_length=1)
    target_category_id: CategoryId


class SplitCategoryOperation(BaseModel):
    """Split a broad category into more specific child categories."""

    operation: Literal["split"] = "split"
    category_id: CategoryId
    new_child_categories: list[NewCategoryDraft] = Field(min_length=2, max_length=10)


class RenameCategoryOperation(BaseModel):
    """Give a category a clearer name."""

    operation: Literal["rename"] = "rename"
    category_id: CategoryId
    new_name: str = Field(min_length=1, max_length=120)


class UpdateDescriptionOperation(BaseModel):
    """Replace a category's description (and optionally its examples)."""

    operation: Literal["update_description"] = "update_description"
    category_id: CategoryId
    new_description: str = Field(min_length=1, max_length=1000)
    new_examples: list[str] | None = Field(default=None, max_length=20)


TaxonomyOperation = Annotated[
    AddCategoryOperation | MergeCategoriesOperation | SplitCategoryOperation | RenameCategoryOperation | UpdateDescriptionOperation,
    Field(discriminator="operation"),
]


class ProposalEvidence(BaseModel):
    """Evidence behind a proposal: which finding triggered it and which products support it."""

    finding_type: str
    summary: str
    product_count: int = Field(ge=0)
    supporting_product_ids: list[str] = Field(default_factory=list)
    example_product_titles: list[str] = Field(default_factory=list)
    affected_category_ids: list[str] = Field(default_factory=list)


class ReviewStatus(StrEnum):
    """Human review state of one proposal."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ProposedChange(BaseModel):
    """One change proposed by the LLM, waiting for human review."""

    proposal_id: str
    operation: TaxonomyOperation
    rationale: str = Field(max_length=2000)
    evidence: ProposalEvidence
    judge_score: float | None = Field(default=None, ge=0, le=1)
    judge_reason: str | None = None
    review_status: ReviewStatus = ReviewStatus.PENDING
    reviewer: str | None = None
    review_note: str | None = None
    reviewed_at: str | None = None
    created_category_ids: list[str] = Field(default_factory=list, description="IDs of categories this proposal created, filled in when applied.")
    removed_category_ids: list[str] = Field(default_factory=list, description="IDs of categories this proposal removed, filled in when applied.")


class ChangeSetStatus(StrEnum):
    """Lifecycle state of a change set."""

    PENDING_REVIEW = "pending_review"
    APPLIED = "applied"
    DISCARDED = "discarded"


class ChangeSet(BaseModel):
    """A group of proposals created by one improvement run, reviewed and applied together."""

    change_set_id: str
    base_version_number: int = Field(ge=1)
    created_at: str = Field(default_factory=current_utc_timestamp)
    status: ChangeSetStatus = ChangeSetStatus.PENDING_REVIEW
    proposals: list[ProposedChange] = Field(default_factory=list)
    rejected_by_judge: list[ProposedChange] = Field(default_factory=list)
    applied_version_number: int | None = None
    applied_by: str | None = None
    applied_at: str | None = None


class ChangeLogEvent(StrEnum):
    """Kinds of events recorded in the taxonomy change log."""

    CREATED = "created"
    APPLIED_CHANGE_SET = "applied_change_set"
    ROLLED_BACK = "rolled_back"


class ChangeLogEntry(BaseModel):
    """One row of the append-only taxonomy change log."""

    timestamp: str = Field(default_factory=current_utc_timestamp)
    event: ChangeLogEvent
    active_version_number: int
    previous_active_version_number: int | None = None
    change_set_id: str | None = None
    actor: str
    summary: str
    operation_summaries: list[str] = Field(default_factory=list)
