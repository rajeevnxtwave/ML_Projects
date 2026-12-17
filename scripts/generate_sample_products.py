"""Generate the synthetic, labelled product set used for Part 1.

The output is deterministic for a given seed. Every product title combines a
fictional brand, a colour and a product type from configs/sample_product_types.yaml.

Usage:
    python scripts/generate_sample_products.py --seed 42
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml

from catalog_ml.classifier.schemas import LabeledProduct
from catalog_ml.common.data_loading import write_jsonl
from catalog_ml.common.logging_setup import configure_logging, get_logger

logger = get_logger(__name__)


def build_products_for_type(product_type: dict, type_index: int, products_per_type: int, brands: list[str], colors: list[str], random_generator: random.Random) -> list[LabeledProduct]:
    """Create several labelled products of one product type."""
    products: list[LabeledProduct] = []
    for copy_index in range(products_per_type):
        brand = random_generator.choice(brands)
        color = random_generator.choice(colors)
        attributes = {**product_type.get("attributes", {}), "brand": brand, "color": color}
        products.append(
            LabeledProduct(
                product_id=f"p{type_index:03d}-{copy_index}",
                title=f"{brand} {product_type['noun']} - {color.title()}",
                description=product_type["description"],
                attributes=attributes,
                expected_category_id=product_type["expected_category_id"],
                reference_category_name=product_type["reference_category_name"],
            )
        )
    return products


def build_injection_products(injection_specs: list[dict]) -> list[LabeledProduct]:
    """Create the products whose descriptions contain prompt-injection attempts."""
    return [
        LabeledProduct(
            product_id=f"inj-{index}",
            title=spec["title"],
            description=spec["description"],
            attributes=spec.get("attributes", {}),
            expected_category_id=spec["expected_category_id"],
            reference_category_name=spec["reference_category_name"],
        )
        for index, spec in enumerate(injection_specs)
    ]


def main() -> None:
    """Parse arguments and write the labelled products as JSON Lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec-file", type=Path, default=Path("configs/sample_product_types.yaml"))
    parser.add_argument("--output-file", type=Path, default=Path("data/sample/products/labeled_products.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    configure_logging()
    specification = yaml.safe_load(arguments.spec_file.read_text(encoding="utf-8"))
    random_generator = random.Random(arguments.seed)
    products: list[LabeledProduct] = []
    for type_index, product_type in enumerate(specification["product_types"]):
        products.extend(
            build_products_for_type(product_type, type_index, specification["products_per_type"], specification["brands"], specification["colors"], random_generator)
        )
    products.extend(build_injection_products(specification.get("prompt_injection_products", [])))
    write_jsonl(arguments.output_file, products)
    gap_count = sum(1 for product in products if product.expected_category_id is None)
    logger.info("Wrote %d products (%d with no fitting category) to %s", len(products), gap_count, arguments.output_file)


if __name__ == "__main__":
    main()
