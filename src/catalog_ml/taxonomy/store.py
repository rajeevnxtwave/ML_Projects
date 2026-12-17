"""File-based, versioned taxonomy store.

Layout on disk::

    <store_directory>/
        versions/v0001.json      one immutable snapshot per version
        active_version.json      which version is currently served
        changelog.jsonl          append-only history of every change

Every change creates a new version file; nothing is edited in place. A
rollback only moves the active-version pointer and records why.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from catalog_ml.common.data_loading import append_jsonl, iterate_jsonl_rows, read_json, write_json
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.taxonomy.models import Category, ChangeLogEntry, ChangeLogEvent, TaxonomyVersion

logger = get_logger(__name__)

VERSION_FILE_PATTERN = "v{version_number:04d}.json"


class TaxonomyStoreError(RuntimeError):
    """Raised for invalid store operations (for example, rolling back to the active version)."""


class TaxonomyVersionNotFoundError(TaxonomyStoreError):
    """Raised when a requested version does not exist."""


class TaxonomyStore:
    """Reads and writes taxonomy versions, the active pointer, and the change log."""

    def __init__(self, store_directory: Path) -> None:
        self.store_directory = store_directory
        self.versions_directory = store_directory / "versions"
        self.active_version_path = store_directory / "active_version.json"
        self.changelog_path = store_directory / "changelog.jsonl"
        self._lock = threading.RLock()

    def is_initialized(self) -> bool:
        """Return True when at least one version has been saved."""
        return self.active_version_path.exists()

    def initialize_from_seed(self, seed_taxonomy_path: Path, actor: str = "system") -> TaxonomyVersion:
        """Create version 1 from a seed file, unless the store already has versions."""
        with self._lock:
            if self.is_initialized():
                return self.load_active_version()
            seed_content = read_json(seed_taxonomy_path)
            categories = [Category.model_validate(row) for row in seed_content["categories"]]
            first_version = TaxonomyVersion(version_number=1, categories=categories, note=seed_content.get("note", "Seed taxonomy"))
            self._write_version_file(first_version)
            self._set_active_version_number(1)
            append_jsonl(
                self.changelog_path,
                ChangeLogEntry(event=ChangeLogEvent.CREATED, active_version_number=1, actor=actor, summary=f"Created version 1 from {seed_taxonomy_path.name}"),
            )
            logger.info("Initialized taxonomy store with %d categories", len(categories))
            return first_version

    def list_version_numbers(self) -> list[int]:
        """Return all saved version numbers in ascending order."""
        if not self.versions_directory.exists():
            return []
        return sorted(int(version_path.stem.removeprefix("v")) for version_path in self.versions_directory.glob("v*.json"))

    def load_version(self, version_number: int) -> TaxonomyVersion:
        """Load one version by number."""
        version_path = self.versions_directory / VERSION_FILE_PATTERN.format(version_number=version_number)
        if not version_path.exists():
            raise TaxonomyVersionNotFoundError(f"Taxonomy version {version_number} does not exist.")
        return TaxonomyVersion.model_validate(read_json(version_path))

    def active_version_number(self) -> int:
        """Return the number of the version currently in use."""
        if not self.is_initialized():
            raise TaxonomyStoreError("The taxonomy store is empty. Initialize it from a seed file first.")
        return int(read_json(self.active_version_path)["active_version_number"])

    def load_active_version(self) -> TaxonomyVersion:
        """Load the version currently in use."""
        return self.load_version(self.active_version_number())

    def save_new_version(self, categories: list[Category], note: str, change_set_id: str | None, actor: str, operation_summaries: list[str]) -> TaxonomyVersion:
        """Save categories as a new version, make it active, and log the change."""
        with self._lock:
            previous_active_number = self.active_version_number()
            new_version_number = max(self.list_version_numbers()) + 1
            new_version = TaxonomyVersion(
                version_number=new_version_number,
                categories=categories,
                note=note,
                created_from_change_set_id=change_set_id,
            )
            self._write_version_file(new_version)
            self._set_active_version_number(new_version_number)
            append_jsonl(
                self.changelog_path,
                ChangeLogEntry(
                    event=ChangeLogEvent.APPLIED_CHANGE_SET,
                    active_version_number=new_version_number,
                    previous_active_version_number=previous_active_number,
                    change_set_id=change_set_id,
                    actor=actor,
                    summary=note,
                    operation_summaries=operation_summaries,
                ),
            )
            logger.info("Saved taxonomy version %d (from change set %s)", new_version_number, change_set_id)
            return new_version

    def rollback_to_version(self, target_version_number: int, actor: str, reason: str) -> TaxonomyVersion:
        """Make an earlier (or any existing) version active again, and log the rollback."""
        with self._lock:
            target_version = self.load_version(target_version_number)
            previous_active_number = self.active_version_number()
            if previous_active_number == target_version_number:
                raise TaxonomyStoreError(f"Version {target_version_number} is already active.")
            self._set_active_version_number(target_version_number)
            append_jsonl(
                self.changelog_path,
                ChangeLogEntry(
                    event=ChangeLogEvent.ROLLED_BACK,
                    active_version_number=target_version_number,
                    previous_active_version_number=previous_active_number,
                    actor=actor,
                    summary=reason,
                ),
            )
            logger.info("Rolled back taxonomy from version %d to %d", previous_active_number, target_version_number)
            return target_version

    def read_changelog(self) -> list[ChangeLogEntry]:
        """Return every change log entry, oldest first."""
        if not self.changelog_path.exists():
            return []
        return [ChangeLogEntry.model_validate(row) for row in iterate_jsonl_rows(self.changelog_path)]

    def _write_version_file(self, version: TaxonomyVersion) -> None:
        """Write a version file atomically and refuse to overwrite an existing one."""
        version_path = self.versions_directory / VERSION_FILE_PATTERN.format(version_number=version.version_number)
        if version_path.exists():
            raise TaxonomyStoreError(f"Version {version.version_number} already exists and versions are immutable.")
        write_file_atomically(version_path, version.model_dump_json(indent=2))

    def _set_active_version_number(self, version_number: int) -> None:
        """Point the store at a different active version."""
        temporary_path = self.active_version_path.with_suffix(".tmp")
        write_json(temporary_path, {"active_version_number": version_number})
        os.replace(temporary_path, self.active_version_path)


def write_file_atomically(file_path: Path, content: str) -> None:
    """Write text to a temporary file and move it into place."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = file_path.with_suffix(file_path.suffix + ".tmp")
    temporary_path.write_text(content + "\n", encoding="utf-8")
    os.replace(temporary_path, file_path)
