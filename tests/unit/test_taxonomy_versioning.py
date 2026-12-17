"""Unit tests for taxonomy models, operations, the versioned store and change sets."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from catalog_ml.taxonomy.change_sets import ChangeSetError, ChangeSetRepository
from catalog_ml.taxonomy.models import (
    AddCategoryOperation,
    Category,
    ChangeLogEvent,
    ChangeSet,
    MergeCategoriesOperation,
    NewCategoryDraft,
    ProposalEvidence,
    ProposedChange,
    RenameCategoryOperation,
    SplitCategoryOperation,
    TaxonomyVersion,
    UpdateDescriptionOperation,
)
from catalog_ml.taxonomy.operations import TaxonomyOperationError, apply_operations, generate_category_id
from catalog_ml.taxonomy.store import TaxonomyStore, TaxonomyStoreError


def small_categories() -> list[Category]:
    return [
        Category(category_id="aa", name="Apparel"),
        Category(category_id="aa-8", name="Shoes", parent_id="aa"),
        Category(category_id="aa-8-1", name="Athletic Shoes", parent_id="aa-8", description="Sport shoes."),
        Category(category_id="aa-8-8", name="Sneakers", parent_id="aa-8", description="Casual sport shoes."),
        Category(category_id="hg", name="Home"),
        Category(category_id="hg-11-7", name="Kitchen Appliances", parent_id="hg"),
    ]


def evidence() -> ProposalEvidence:
    return ProposalEvidence(finding_type="test", summary="test evidence", product_count=2, supporting_product_ids=["p1", "p2"])


# --- Models -----------------------------------------------------------------


def test_taxonomy_version_rejects_duplicate_ids() -> None:
    with pytest.raises(ValidationError, match="Duplicate"):
        TaxonomyVersion(version_number=1, categories=[Category(category_id="a", name="A"), Category(category_id="a", name="A2")])


def test_taxonomy_version_rejects_unknown_parent() -> None:
    with pytest.raises(ValidationError, match="unknown parent"):
        TaxonomyVersion(version_number=1, categories=[Category(category_id="a", name="A", parent_id="missing")])


def test_taxonomy_version_rejects_cycles() -> None:
    with pytest.raises(ValidationError, match="Cycle"):
        TaxonomyVersion(version_number=1, categories=[Category(category_id="a", name="A", parent_id="b"), Category(category_id="b", name="B", parent_id="a")])


def test_category_id_must_be_safe() -> None:
    with pytest.raises(ValidationError):
        Category(category_id="../etc", name="Bad")


def test_paths_and_leaves() -> None:
    version = TaxonomyVersion(version_number=1, categories=small_categories())
    assert version.path_text("aa-8-1") == "Apparel > Shoes > Athletic Shoes"
    assert {leaf.category_id for leaf in version.leaf_categories()} == {"aa-8-1", "aa-8-8", "hg-11-7"}


# --- Operations -------------------------------------------------------------


def test_generate_category_id_is_unique_and_readable() -> None:
    assert generate_category_id("Pet Supplies", set()) == "new-pet-supplies"
    assert generate_category_id("Pet Supplies", {"new-pet-supplies"}) == "new-pet-supplies-2"


def test_add_category() -> None:
    operation = AddCategoryOperation(parent_id="hg", new_category=NewCategoryDraft(name="Pet Supplies", description="For pets."))
    categories, outcomes = apply_operations(small_categories(), [operation])
    added = next(category for category in categories if category.name == "Pet Supplies")
    assert added.parent_id == "hg"
    assert added.category_id in outcomes[0].affected_category_ids


def test_add_category_rejects_duplicate_sibling_name() -> None:
    operation = AddCategoryOperation(parent_id="aa-8", new_category=NewCategoryDraft(name="sneakers", description="dup"))
    with pytest.raises(TaxonomyOperationError, match="already exists"):
        apply_operations(small_categories(), [operation])


def test_merge_moves_children_and_removes_source() -> None:
    operation = MergeCategoriesOperation(source_category_ids=["aa-8-8"], target_category_id="aa-8-1")
    categories, outcomes = apply_operations(small_categories(), [operation])
    assert "aa-8-8" not in {category.category_id for category in categories}
    assert outcomes[0].removed_category_ids == ["aa-8-8"]


def test_merge_into_own_descendant_is_rejected() -> None:
    operation = MergeCategoriesOperation(source_category_ids=["aa-8"], target_category_id="aa-8-1")
    with pytest.raises(TaxonomyOperationError, match="descendant"):
        apply_operations(small_categories(), [operation])


def test_split_creates_children_under_broad_category() -> None:
    operation = SplitCategoryOperation(
        category_id="hg-11-7",
        new_child_categories=[NewCategoryDraft(name="Coffee Makers", description="Brew coffee."), NewCategoryDraft(name="Air Fryers", description="Fry with air.")],
    )
    categories, _ = apply_operations(small_categories(), [operation])
    children = [category for category in categories if category.parent_id == "hg-11-7"]
    assert {child.name for child in children} == {"Coffee Makers", "Air Fryers"}


def test_rename_and_update_description() -> None:
    operations = [
        RenameCategoryOperation(category_id="aa-8-8", new_name="Casual Sneakers"),
        UpdateDescriptionOperation(category_id="aa-8-8", new_description="Everyday shoes.", new_examples=["canvas sneaker"]),
    ]
    categories, _ = apply_operations(small_categories(), operations)
    updated = next(category for category in categories if category.category_id == "aa-8-8")
    assert (updated.name, updated.description, updated.examples) == ("Casual Sneakers", "Everyday shoes.", ["canvas sneaker"])


def test_operation_on_unknown_category_fails_clearly() -> None:
    with pytest.raises(TaxonomyOperationError, match="does not exist"):
        apply_operations(small_categories(), [RenameCategoryOperation(category_id="zz", new_name="Z")])


# --- Store ------------------------------------------------------------------


def test_store_initializes_once_from_seed(tmp_path: Path, seed_taxonomy_copy: Path) -> None:
    store = TaxonomyStore(tmp_path / "store")
    first_version = store.initialize_from_seed(seed_taxonomy_copy)
    again = store.initialize_from_seed(seed_taxonomy_copy)
    assert first_version.version_number == again.version_number == 1
    assert store.list_version_numbers() == [1]


def test_store_saves_new_versions_and_rolls_back(tmp_path: Path, seed_taxonomy_copy: Path) -> None:
    store = TaxonomyStore(tmp_path / "store")
    first_version = store.initialize_from_seed(seed_taxonomy_copy)
    second_version = store.save_new_version(first_version.categories[:-1], note="drop last", change_set_id=None, actor="tester", operation_summaries=["x"])
    assert store.active_version_number() == 2
    assert len(second_version.categories) == len(first_version.categories) - 1
    store.rollback_to_version(1, actor="tester", reason="bad change")
    assert store.active_version_number() == 1
    assert store.list_version_numbers() == [1, 2], "rollback must not delete versions"
    events = [entry.event for entry in store.read_changelog()]
    assert events == [ChangeLogEvent.CREATED, ChangeLogEvent.APPLIED_CHANGE_SET, ChangeLogEvent.ROLLED_BACK]


def test_store_rejects_rollback_to_unknown_or_active_version(tmp_path: Path, seed_taxonomy_copy: Path) -> None:
    store = TaxonomyStore(tmp_path / "store")
    store.initialize_from_seed(seed_taxonomy_copy)
    with pytest.raises(TaxonomyStoreError):
        store.rollback_to_version(7, actor="t", reason="r")
    with pytest.raises(TaxonomyStoreError):
        store.rollback_to_version(1, actor="t", reason="r")


# --- Change sets ------------------------------------------------------------


def make_change_set(base_version_number: int = 1) -> ChangeSet:
    return ChangeSet(
        change_set_id="cs-abc123",
        base_version_number=base_version_number,
        proposals=[
            ProposedChange(proposal_id="prop-1", operation=RenameCategoryOperation(category_id="aa-1-13", new_name="Tops"), rationale="r", evidence=evidence()),
            ProposedChange(
                proposal_id="prop-2",
                operation=AddCategoryOperation(parent_id=None, new_category=NewCategoryDraft(name="Pet Supplies", description="Pets.")),
                rationale="r",
                evidence=evidence(),
            ),
        ],
    )


def test_change_set_cannot_be_applied_while_proposals_are_pending(tmp_path: Path, seed_taxonomy_copy: Path) -> None:
    store = TaxonomyStore(tmp_path / "store")
    store.initialize_from_seed(seed_taxonomy_copy)
    repository = ChangeSetRepository(tmp_path / "change_sets")
    repository.save(make_change_set())
    repository.review_proposal("cs-abc123", "prop-1", approve=True, reviewer="dana")
    with pytest.raises(ChangeSetError, match="pending"):
        repository.apply_approved("cs-abc123", store, reviewer="dana")


def test_only_approved_proposals_are_applied(tmp_path: Path, seed_taxonomy_copy: Path) -> None:
    store = TaxonomyStore(tmp_path / "store")
    store.initialize_from_seed(seed_taxonomy_copy)
    repository = ChangeSetRepository(tmp_path / "change_sets")
    repository.save(make_change_set())
    repository.review_proposal("cs-abc123", "prop-1", approve=True, reviewer="dana")
    repository.review_proposal("cs-abc123", "prop-2", approve=False, reviewer="dana", review_note="not now")
    new_version, outcomes = repository.apply_approved("cs-abc123", store, reviewer="dana")
    assert new_version.version_number == 2
    assert new_version.get_category("aa-1-13").name == "Tops"
    assert all(category.name != "Pet Supplies" for category in new_version.categories)
    assert len(outcomes) == 1
    applied = repository.load("cs-abc123")
    assert applied.status.value == "applied" and applied.applied_version_number == 2
    with pytest.raises(ChangeSetError):
        repository.review_proposal("cs-abc123", "prop-1", approve=False, reviewer="dana")


def test_change_set_built_on_old_version_is_refused(tmp_path: Path, seed_taxonomy_copy: Path) -> None:
    store = TaxonomyStore(tmp_path / "store")
    first_version = store.initialize_from_seed(seed_taxonomy_copy)
    store.save_new_version(first_version.categories, note="v2", change_set_id=None, actor="t", operation_summaries=[])
    repository = ChangeSetRepository(tmp_path / "change_sets")
    repository.save(make_change_set(base_version_number=1))
    for proposal_id in ("prop-1", "prop-2"):
        repository.review_proposal("cs-abc123", proposal_id, approve=True, reviewer="dana")
    with pytest.raises(ChangeSetError, match="Re-run"):
        repository.apply_approved("cs-abc123", store, reviewer="dana")


def test_change_set_ids_cannot_escape_the_folder(tmp_path: Path) -> None:
    with pytest.raises(ChangeSetError, match="Invalid"):
        ChangeSetRepository(tmp_path).load("../../etc/passwd")
