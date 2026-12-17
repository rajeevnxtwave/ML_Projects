"""Small, shared helpers for reading and writing data files."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

ModelType = TypeVar("ModelType", bound=BaseModel)


class DataFileError(ValueError):
    """Raised when a data file is missing or has an invalid row."""


def iterate_jsonl_rows(file_path: Path) -> Iterator[dict[str, Any]]:
    """Yield one dictionary per non-empty line of a JSON Lines file."""
    if not file_path.exists():
        raise DataFileError(f"Data file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as jsonl_file:
        for line_number, line in enumerate(jsonl_file, start=1):
            stripped_line = line.strip()
            if not stripped_line:
                continue
            try:
                yield json.loads(stripped_line)
            except json.JSONDecodeError as error:
                raise DataFileError(f"{file_path}:{line_number} is not valid JSON: {error}") from error


def load_jsonl_as_models(file_path: Path, model_class: type[ModelType]) -> list[ModelType]:
    """Read a JSON Lines file and validate every row against a Pydantic model."""
    validated_rows: list[ModelType] = []
    for row_number, row in enumerate(iterate_jsonl_rows(file_path), start=1):
        try:
            validated_rows.append(model_class.model_validate(row))
        except ValidationError as error:
            raise DataFileError(f"{file_path} row {row_number} is invalid: {error}") from error
    return validated_rows


def write_jsonl(file_path: Path, rows: Iterable[BaseModel | dict[str, Any]]) -> None:
    """Write rows (Pydantic models or dictionaries) to a JSON Lines file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as jsonl_file:
        for row in rows:
            row_dictionary = row.model_dump(mode="json") if isinstance(row, BaseModel) else row
            jsonl_file.write(json.dumps(row_dictionary, ensure_ascii=False, sort_keys=True) + "\n")


def append_jsonl(file_path: Path, row: BaseModel | dict[str, Any]) -> None:
    """Append a single row to a JSON Lines file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    row_dictionary = row.model_dump(mode="json") if isinstance(row, BaseModel) else row
    with file_path.open("a", encoding="utf-8") as jsonl_file:
        jsonl_file.write(json.dumps(row_dictionary, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(file_path: Path, content: BaseModel | dict[str, Any] | list[Any]) -> None:
    """Write a JSON document with stable key order, creating parent folders."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    serializable_content = content.model_dump(mode="json") if isinstance(content, BaseModel) else content
    file_path.write_text(json.dumps(serializable_content, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def read_json(file_path: Path) -> Any:
    """Read a JSON document."""
    if not file_path.exists():
        raise DataFileError(f"Data file not found: {file_path}")
    return json.loads(file_path.read_text(encoding="utf-8"))
