"""Pure functions that apply proposed operations to a list of categories."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from catalog_ml.taxonomy.models import (
    AddCategoryOperation,
    Category,
    MergeCategoriesOperation,
    NewCategoryDraft,
    RenameCategoryOperation,
    SplitCategoryOperation,
    TaxonomyOperation,
    UpdateDescriptionOperation,
    validate_category_tree,
)

NEW_CATEGORY_ID_PREFIX = "new-"
NON_ALPHANUMERIC_PATTERN = re.compile(r"[^a-z0-9]+")


class TaxonomyOperationError(ValueError):
    """Raised when an operation cannot be applied to the current taxonomy."""


class OperationOutcome(BaseModel):
    """What an applied operation changed."""

    summary: str
    affected_category_ids: list[str] = Field(default_factory=list)
    removed_category_ids: list[str] = Field(default_factory=list)


def slugify_category_name(category_name: str) -> str:
    """Turn a category name into a lowercase, dash-separated slug."""
    slug = NON_ALPHANUMERIC_PATTERN.sub("-", category_name.lower()).strip("-")
    return slug or "category"


def generate_category_id(category_name: str, existing_category_ids: set[str]) -> str:
    """Create a unique, readable ID for a new category."""
    base_id = (NEW_CATEGORY_ID_PREFIX + slugify_category_name(category_name))[:60].rstrip("-")
    candidate_id = base_id
    suffix_number = 2
    while candidate_id in existing_category_ids:
        candidate_id = f"{base_id}-{suffix_number}"
        suffix_number += 1
    return candidate_id


def require_category(categories_by_id: dict[str, Category], category_id: str) -> Category:
    """Return a category or raise a clear error if it does not exist."""
    if category_id not in categories_by_id:
        raise TaxonomyOperationError(f"Category '{category_id}' does not exist in this taxonomy version.")
    return categories_by_id[category_id]


def create_category_from_draft(draft: NewCategoryDraft, parent_id: str | None, categories_by_id: dict[str, Category]) -> Category:
    """Build a new category with a unique ID and register it in the lookup."""
    sibling_names = {category.name.lower() for category in categories_by_id.values() if category.parent_id == parent_id}
    if draft.name.lower() in sibling_names:
        raise TaxonomyOperationError(f"A category named '{draft.name}' already exists under '{parent_id}'.")
    new_category = Category(
        category_id=generate_category_id(draft.name, set(categories_by_id)),
        name=draft.name,
        parent_id=parent_id,
        description=draft.description,
        examples=draft.examples,
    )
    categories_by_id[new_category.category_id] = new_category
    return new_category


def apply_add(categories_by_id: dict[str, Category], operation: AddCategoryOperation) -> OperationOutcome:
    """Add a new category."""
    if operation.parent_id is not None:
        require_category(categories_by_id, operation.parent_id)
    new_category = create_category_from_draft(operation.new_category, operation.parent_id, categories_by_id)
    return OperationOutcome(
        summary=f"Added '{new_category.name}' ({new_category.category_id}) under {operation.parent_id or 'the root'}",
        affected_category_ids=[new_category.category_id] + ([operation.parent_id] if operation.parent_id else []),
    )


def apply_merge(categories_by_id: dict[str, Category], operation: MergeCategoriesOperation) -> OperationOutcome:
    """Merge source categories into a target; their children move to the target."""
    target_category = require_category(categories_by_id, operation.target_category_id)
    for source_category_id in operation.source_category_ids:
        if source_category_id == target_category.category_id:
            raise TaxonomyOperationError("A category cannot be merged into itself.")
        require_category(categories_by_id, source_category_id)
        target_ancestor_ids = collect_ancestor_ids(categories_by_id, target_category.category_id)
        if source_category_id in target_ancestor_ids:
            raise TaxonomyOperationError(f"Cannot merge '{source_category_id}' into its own descendant '{target_category.category_id}'.")
    for source_category_id in operation.source_category_ids:
        for category_id, category in list(categories_by_id.items()):
            if category.parent_id == source_category_id:
                categories_by_id[category_id] = category.model_copy(update={"parent_id": target_category.category_id})
        del categories_by_id[source_category_id]
    return OperationOutcome(
        summary=f"Merged {', '.join(operation.source_category_ids)} into '{target_category.name}' ({target_category.category_id})",
        affected_category_ids=[target_category.category_id, *operation.source_category_ids],
        removed_category_ids=list(operation.source_category_ids),
    )


def apply_split(categories_by_id: dict[str, Category], operation: SplitCategoryOperation) -> OperationOutcome:
    """Create more specific children under a broad category."""
    broad_category = require_category(categories_by_id, operation.category_id)
    new_categories = [create_category_from_draft(draft, broad_category.category_id, categories_by_id) for draft in operation.new_child_categories]
    new_names = ", ".join(f"'{category.name}'" for category in new_categories)
    return OperationOutcome(
        summary=f"Split '{broad_category.name}' ({broad_category.category_id}) into {new_names}",
        affected_category_ids=[broad_category.category_id] + [category.category_id for category in new_categories],
    )


def apply_rename(categories_by_id: dict[str, Category], operation: RenameCategoryOperation) -> OperationOutcome:
    """Rename a category."""
    category = require_category(categories_by_id, operation.category_id)
    categories_by_id[category.category_id] = category.model_copy(update={"name": operation.new_name})
    return OperationOutcome(
        summary=f"Renamed '{category.name}' ({category.category_id}) to '{operation.new_name}'",
        affected_category_ids=[category.category_id],
    )


def apply_update_description(categories_by_id: dict[str, Category], operation: UpdateDescriptionOperation) -> OperationOutcome:
    """Replace a category's description and, optionally, its examples."""
    category = require_category(categories_by_id, operation.category_id)
    updates: dict[str, object] = {"description": operation.new_description}
    if operation.new_examples is not None:
        updates["examples"] = operation.new_examples
    categories_by_id[category.category_id] = category.model_copy(update=updates)
    return OperationOutcome(summary=f"Updated description of '{category.name}' ({category.category_id})", affected_category_ids=[category.category_id])


def collect_ancestor_ids(categories_by_id: dict[str, Category], category_id: str) -> set[str]:
    """Return the IDs of every ancestor of a category."""
    ancestor_ids: set[str] = set()
    parent_id = categories_by_id[category_id].parent_id
    while parent_id is not None and parent_id in categories_by_id:
        ancestor_ids.add(parent_id)
        parent_id = categories_by_id[parent_id].parent_id
    return ancestor_ids


def apply_operation(categories_by_id: dict[str, Category], operation: TaxonomyOperation) -> OperationOutcome:
    """Apply one operation in place and describe what changed."""
    if isinstance(operation, AddCategoryOperation):
        return apply_add(categories_by_id, operation)
    if isinstance(operation, MergeCategoriesOperation):
        return apply_merge(categories_by_id, operation)
    if isinstance(operation, SplitCategoryOperation):
        return apply_split(categories_by_id, operation)
    if isinstance(operation, RenameCategoryOperation):
        return apply_rename(categories_by_id, operation)
    if isinstance(operation, UpdateDescriptionOperation):
        return apply_update_description(categories_by_id, operation)
    raise TaxonomyOperationError(f"Unsupported operation type: {type(operation).__name__}")


def apply_operations(categories: list[Category], operations: list[TaxonomyOperation]) -> tuple[list[Category], list[OperationOutcome]]:
    """Apply operations in order to a copy of the categories and validate the result."""
    categories_by_id = {category.category_id: category for category in categories}
    outcomes = [apply_operation(categories_by_id, operation) for operation in operations]
    updated_categories = list(categories_by_id.values())
    try:
        validate_category_tree(updated_categories)
    except ValueError as error:
        raise TaxonomyOperationError(f"The change set would produce an invalid taxonomy: {error}") from error
    return updated_categories, outcomes
