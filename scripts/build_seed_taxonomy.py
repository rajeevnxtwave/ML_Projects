"""Build the seed taxonomy from the Shopify open product taxonomy.

Usage:
    python scripts/build_seed_taxonomy.py                       # download from GitHub
    python scripts/build_seed_taxonomy.py --categories-file categories.txt
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import httpx
import yaml

from catalog_ml.common.data_loading import write_json
from catalog_ml.common.logging_setup import configure_logging, get_logger
from catalog_ml.taxonomy.models import Category, validate_category_tree

logger = get_logger(__name__)

CATEGORY_LINE_PATTERN = re.compile(r"^gid://shopify/TaxonomyCategory/(?P<category_id>[a-z0-9-]+)\s+:\s+(?P<path>.+)$")


def read_categories_text(categories_file: Path | None, source_url: str) -> str:
    """Return the Shopify categories.txt contents, from a local file or by download."""
    if categories_file is not None:
        return categories_file.read_text(encoding="utf-8")
    logger.info("Downloading %s", source_url)
    response = httpx.get(source_url, timeout=60, follow_redirects=True)
    response.raise_for_status()
    return response.text


def parse_shopify_category_paths(categories_text: str) -> dict[str, list[str]]:
    """Map each Shopify category ID to its list of path names."""
    paths_by_id: dict[str, list[str]] = {}
    for line in categories_text.splitlines():
        match = CATEGORY_LINE_PATTERN.match(line.strip())
        if match:
            paths_by_id[match.group("category_id")] = match.group("path").split(" > ")
    return paths_by_id


def default_parent_id(category_id: str) -> str | None:
    """Shopify IDs encode the parent: 'aa-1-13' has parent 'aa-1'."""
    return category_id.rsplit("-", 1)[0] if "-" in category_id else None


def build_seed_categories(selection: dict, paths_by_id: dict[str, list[str]]) -> list[Category]:
    """Create Category objects for every selected Shopify ID."""
    seed_categories: list[Category] = []
    for selected in selection["categories"]:
        category_id = selected["id"]
        if category_id not in paths_by_id:
            raise ValueError(f"Category {category_id} is not in the Shopify taxonomy file.")
        seed_categories.append(
            Category(
                category_id=category_id,
                name=paths_by_id[category_id][-1],
                parent_id=selected.get("parent", default_parent_id(category_id)),
                description=selected.get("description", ""),
                examples=selected.get("examples", []),
            )
        )
    validate_category_tree(seed_categories)
    return seed_categories


def main() -> None:
    """Parse arguments and write the seed taxonomy JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-file", type=Path, default=Path("configs/seed_taxonomy_selection.yaml"))
    parser.add_argument("--categories-file", type=Path, default=None)
    parser.add_argument("--output-file", type=Path, default=Path("data/sample/taxonomy/seed_taxonomy.json"))
    arguments = parser.parse_args()
    configure_logging()
    selection = yaml.safe_load(arguments.selection_file.read_text(encoding="utf-8"))
    paths_by_id = parse_shopify_category_paths(read_categories_text(arguments.categories_file, selection["source_url"]))
    seed_categories = build_seed_categories(selection, paths_by_id)
    write_json(
        arguments.output_file,
        {
            "note": "Seed taxonomy: a subset of the Shopify open product taxonomy (MIT licence) with descriptions written for this project.",
            "source_url": selection["source_url"],
            "categories": [category.model_dump() for category in seed_categories],
        },
    )
    logger.info("Wrote %d categories to %s", len(seed_categories), arguments.output_file)


if __name__ == "__main__":
    main()
