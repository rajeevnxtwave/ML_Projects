"""Pending change sets and the human-in-the-loop review and release flow.

1. An improvement run saves its proposals as a change set with status ``pending_review``.
2. A reviewer approves or rejects each proposal.
3. Once no proposal is pending, the change set can be applied. Only approved
   proposals are applied, producing a new taxonomy version and a change log entry.
"""

from __future__ import annotations

import threading
import uuid
from pathlib import Path

from catalog_ml.common.data_loading import read_json
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.taxonomy.models import ChangeSet, ChangeSetStatus, ProposedChange, ReviewStatus, TaxonomyVersion, current_utc_timestamp
from catalog_ml.taxonomy.operations import OperationOutcome, apply_operations
from catalog_ml.taxonomy.store import TaxonomyStore, write_file_atomically

logger = get_logger(__name__)


class ChangeSetError(RuntimeError):
    """Raised when a change set cannot be reviewed or applied."""


class ChangeSetNotFoundError(ChangeSetError):
    """Raised when a change set or proposal does not exist."""


def new_change_set_id() -> str:
    """Return a new unique change set ID."""
    return f"cs-{uuid.uuid4().hex[:12]}"


class ChangeSetRepository:
    """Stores change sets as one JSON file each."""

    def __init__(self, change_set_directory: Path) -> None:
        self.change_set_directory = change_set_directory
        self._lock = threading.RLock()

    def save(self, change_set: ChangeSet) -> None:
        """Write a change set to disk."""
        with self._lock:
            write_file_atomically(self._path_for(change_set.change_set_id), change_set.model_dump_json(indent=2))

    def load(self, change_set_id: str) -> ChangeSet:
        """Load a change set by ID."""
        change_set_path = self._path_for(change_set_id)
        if not change_set_path.exists():
            raise ChangeSetNotFoundError(f"Change set '{change_set_id}' does not exist.")
        return ChangeSet.model_validate(read_json(change_set_path))

    def list_change_sets(self, status: ChangeSetStatus | None = None) -> list[ChangeSet]:
        """Return all change sets, optionally filtered by status, oldest first."""
        if not self.change_set_directory.exists():
            return []
        change_sets = [ChangeSet.model_validate(read_json(path)) for path in sorted(self.change_set_directory.glob("cs-*.json"))]
        filtered = [change_set for change_set in change_sets if status is None or change_set.status == status]
        return sorted(filtered, key=lambda change_set: change_set.created_at)

    def review_proposal(self, change_set_id: str, proposal_id: str, approve: bool, reviewer: str, review_note: str | None = None) -> ChangeSet:
        """Record a reviewer's decision on one proposal."""
        with self._lock:
            change_set = self.load(change_set_id)
            if change_set.status != ChangeSetStatus.PENDING_REVIEW:
                raise ChangeSetError(f"Change set '{change_set_id}' is {change_set.status.value} and can no longer be reviewed.")
            proposal = find_proposal(change_set, proposal_id)
            proposal.review_status = ReviewStatus.APPROVED if approve else ReviewStatus.REJECTED
            proposal.reviewer = reviewer
            proposal.review_note = review_note
            proposal.reviewed_at = current_utc_timestamp()
            self.save(change_set)
            logger.info("%s %s proposal %s in %s", reviewer, proposal.review_status.value, proposal_id, change_set_id)
            return change_set

    def discard(self, change_set_id: str, reviewer: str) -> ChangeSet:
        """Close a change set without applying anything."""
        with self._lock:
            change_set = self.load(change_set_id)
            if change_set.status != ChangeSetStatus.PENDING_REVIEW:
                raise ChangeSetError(f"Change set '{change_set_id}' is already {change_set.status.value}.")
            change_set.status = ChangeSetStatus.DISCARDED
            change_set.applied_by = reviewer
            change_set.applied_at = current_utc_timestamp()
            self.save(change_set)
            return change_set

    def apply_approved(self, change_set_id: str, taxonomy_store: TaxonomyStore, reviewer: str) -> tuple[TaxonomyVersion, list[OperationOutcome]]:
        """Apply the approved proposals of a fully reviewed change set as a new version."""
        with self._lock:
            change_set = self.load(change_set_id)
            ensure_change_set_can_be_applied(change_set, taxonomy_store.active_version_number())
            approved_proposals = [proposal for proposal in change_set.proposals if proposal.review_status == ReviewStatus.APPROVED]
            base_version = taxonomy_store.load_version(change_set.base_version_number)
            updated_categories, outcomes = apply_operations(base_version.categories, [proposal.operation for proposal in approved_proposals])
            operation_summaries = [outcome.summary for outcome in outcomes]
            base_category_ids = {category.category_id for category in base_version.categories}
            for proposal, outcome in zip(approved_proposals, outcomes):
                proposal.created_category_ids = [category_id for category_id in outcome.affected_category_ids if category_id not in base_category_ids]
                proposal.removed_category_ids = outcome.removed_category_ids
            new_version = taxonomy_store.save_new_version(
                categories=updated_categories,
                note=f"Applied {len(approved_proposals)} approved proposal(s) from change set {change_set_id}",
                change_set_id=change_set_id,
                actor=reviewer,
                operation_summaries=operation_summaries,
            )
            change_set.status = ChangeSetStatus.APPLIED
            change_set.applied_version_number = new_version.version_number
            change_set.applied_by = reviewer
            change_set.applied_at = current_utc_timestamp()
            self.save(change_set)
            return new_version, outcomes

    def _path_for(self, change_set_id: str) -> Path:
        """Return the file path for a change set, refusing IDs that could escape the folder."""
        if not change_set_id.startswith("cs-") or not change_set_id.replace("-", "").isalnum():
            raise ChangeSetNotFoundError(f"Invalid change set ID: {change_set_id!r}")
        return self.change_set_directory / f"{change_set_id}.json"


def find_proposal(change_set: ChangeSet, proposal_id: str) -> ProposedChange:
    """Return the proposal with the given ID from a change set."""
    for proposal in change_set.proposals:
        if proposal.proposal_id == proposal_id:
            return proposal
    raise ChangeSetNotFoundError(f"Proposal '{proposal_id}' is not in change set '{change_set.change_set_id}'.")


def ensure_change_set_can_be_applied(change_set: ChangeSet, active_version_number: int) -> None:
    """Raise a clear error if a change set is not ready to be applied."""
    if change_set.status != ChangeSetStatus.PENDING_REVIEW:
        raise ChangeSetError(f"Change set '{change_set.change_set_id}' is {change_set.status.value} and cannot be applied.")
    pending_ids = [proposal.proposal_id for proposal in change_set.proposals if proposal.review_status == ReviewStatus.PENDING]
    if pending_ids:
        raise ChangeSetError(f"Review every proposal before applying. Still pending: {', '.join(pending_ids)}")
    if not any(proposal.review_status == ReviewStatus.APPROVED for proposal in change_set.proposals):
        raise ChangeSetError("No proposal was approved, so there is nothing to apply. Discard the change set instead.")
    if change_set.base_version_number != active_version_number:
        raise ChangeSetError(
            f"Change set was built on version {change_set.base_version_number} but version {active_version_number} is active. "
            "Re-run the improvement analysis on the active version."
        )
