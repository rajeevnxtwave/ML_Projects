"""Part 2 commands for the ``catalog-ml`` CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from catalog_ml.common.config import Settings
from catalog_ml.recommender.inference import RecommendationRequest
from catalog_ml.recommender.workflow import RecommenderWorkflow


def print_json(content: object) -> None:
    """Write JSON to standard output (the command's result)."""
    sys.stdout.write(json.dumps(content, indent=2, ensure_ascii=False, default=str) + "\n")


def handle_train(arguments: argparse.Namespace, settings: Settings) -> None:
    """Train the GenRec-style recommender."""
    training_result = RecommenderWorkflow(settings).train()
    print_json(training_result.model_dump())


def handle_evaluate(arguments: argparse.Namespace, settings: Settings) -> None:
    """Compare the trained model with the baselines."""
    report = RecommenderWorkflow(settings).evaluate(arguments.checkpoint)
    print_json(report.model_dump())


def handle_recommend(arguments: argparse.Namespace, settings: Settings) -> None:
    """Recommend for one request read from a JSON file."""
    request = RecommendationRequest.model_validate_json(Path(arguments.request_file).read_text(encoding="utf-8"))
    response = RecommenderWorkflow(settings).load_service(arguments.checkpoint).recommend([request])[0]
    print_json(response.model_dump())


def add_recommender_commands(subparsers: argparse._SubParsersAction) -> None:
    """Register the Part 2 commands."""
    subparsers.add_parser("recommender-train", help="Train the GenRec-style recommender.").set_defaults(handler=handle_train)
    evaluate_parser = subparsers.add_parser("recommender-evaluate", help="Compare the recommender with the baselines on the test split.")
    evaluate_parser.add_argument("--checkpoint", type=Path, default=None)
    evaluate_parser.set_defaults(handler=handle_evaluate)
    recommend_parser = subparsers.add_parser("recommend", help="Recommend items for a request JSON file.")
    recommend_parser.add_argument("--request-file", required=True)
    recommend_parser.add_argument("--checkpoint", type=Path, default=None)
    recommend_parser.set_defaults(handler=handle_recommend)
