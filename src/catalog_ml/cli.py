"""Command-line entry point: ``catalog-ml <command>``.

Part 1 (taxonomy):  taxonomy-init, classify, evaluate, improve, show-change-set,
                    review, apply, discard, rollback, changelog
Part 2 (recommender): recommender-train, recommender-evaluate, recommend
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable

from catalog_ml.common.config import Settings, get_settings
from catalog_ml.common.logging_setup import configure_logging, get_logger
from catalog_ml.common.reproducibility import set_global_random_seed
from catalog_ml.recommender.cli_commands import add_recommender_commands

logger = get_logger(__name__)

CommandHandler = Callable[[argparse.Namespace, Settings], None]


def print_json(content: object) -> None:
    """Write JSON to standard output (this is the command's result, not a log line)."""
    sys.stdout.write(json.dumps(content, indent=2, ensure_ascii=False, default=str) + "\n")


def build_taxonomy_workflow(settings: Settings):  # noqa: ANN201 - imported lazily to keep CLI start-up fast
    """Create the Part 1 workflow."""
    from catalog_ml.improvement.workflow import TaxonomyWorkflow

    return TaxonomyWorkflow(settings)


def handle_taxonomy_init(arguments: argparse.Namespace, settings: Settings) -> None:
    """Create taxonomy version 1 from the seed file."""
    taxonomy_version = build_taxonomy_workflow(settings).initialize_taxonomy()
    print_json({"active_version_number": taxonomy_version.version_number, "category_count": len(taxonomy_version.categories)})


def handle_classify(arguments: argparse.Namespace, settings: Settings) -> None:
    """Classify the labelled sample with a taxonomy version (the active one by default)."""
    workflow = build_taxonomy_workflow(settings)
    workflow.initialize_taxonomy()
    classified_products = workflow.classify_labeled_products(arguments.version)
    print_json({"classified_product_count": len(classified_products), "llm_usage": workflow.llm_client.usage_tracker.totals.model_dump()})


def handle_evaluate(arguments: argparse.Namespace, settings: Settings) -> None:
    """Evaluate saved classifications of one version against the labels."""
    report = build_taxonomy_workflow(settings).evaluate_version(arguments.version)
    print_json(report.model_dump(exclude={"per_category", "calibration_bins"}))


def handle_improve(arguments: argparse.Namespace, settings: Settings) -> None:
    """Run one improvement cycle and save a pending change set."""
    workflow = build_taxonomy_workflow(settings)
    run_result = workflow.run_improvement()
    print_json(
        {
            "change_set_id": run_result.change_set.change_set_id,
            "finding_count": len(run_result.findings),
            "proposal_count": len(run_result.change_set.proposals),
            "filtered_by_judge_count": len(run_result.change_set.rejected_by_judge),
            "llm_usage": workflow.llm_client.usage_tracker.totals.model_dump(),
        }
    )


def handle_show_change_set(arguments: argparse.Namespace, settings: Settings) -> None:
    """Print a change set with its proposals."""
    workflow = build_taxonomy_workflow(settings)
    print_json(workflow.change_set_repository.load(arguments.change_set).model_dump(mode="json"))


def handle_review(arguments: argparse.Namespace, settings: Settings) -> None:
    """Approve or reject proposals in a change set."""
    repository = build_taxonomy_workflow(settings).change_set_repository
    change_set = repository.load(arguments.change_set)
    approve_ids = [proposal.proposal_id for proposal in change_set.proposals] if arguments.approve_all else arguments.approve
    for proposal_id in approve_ids:
        change_set = repository.review_proposal(arguments.change_set, proposal_id, True, arguments.reviewer, arguments.note)
    for proposal_id in arguments.reject:
        change_set = repository.review_proposal(arguments.change_set, proposal_id, False, arguments.reviewer, arguments.note)
    print_json({proposal.proposal_id: proposal.review_status.value for proposal in change_set.proposals})


def handle_discard(arguments: argparse.Namespace, settings: Settings) -> None:
    """Close a pending change set without applying it."""
    change_set = build_taxonomy_workflow(settings).change_set_repository.discard(arguments.change_set, arguments.reviewer)
    print_json({"change_set_id": change_set.change_set_id, "status": change_set.status.value})


def handle_apply(arguments: argparse.Namespace, settings: Settings) -> None:
    """Apply a fully reviewed change set, re-classify affected products, and report before/after."""
    apply_result = build_taxonomy_workflow(settings).apply_change_set(arguments.change_set, arguments.reviewer)
    print_json(apply_result.model_dump(mode="json", exclude={"report_before": {"per_category", "calibration_bins"}, "report_after": {"per_category", "calibration_bins"}}))


def handle_rollback(arguments: argparse.Namespace, settings: Settings) -> None:
    """Make an earlier taxonomy version active again."""
    taxonomy_version = build_taxonomy_workflow(settings).rollback(arguments.to_version, arguments.reviewer, arguments.reason)
    print_json({"active_version_number": taxonomy_version.version_number})


def handle_changelog(arguments: argparse.Namespace, settings: Settings) -> None:
    """Print the taxonomy change log."""
    entries = build_taxonomy_workflow(settings).taxonomy_store.read_changelog()
    print_json([entry.model_dump(mode="json") for entry in entries])


def add_taxonomy_commands(subparsers: argparse._SubParsersAction) -> None:
    """Register the Part 1 commands."""
    subparsers.add_parser("taxonomy-init", help="Create taxonomy version 1 from the seed file.").set_defaults(handler=handle_taxonomy_init)
    classify_parser = subparsers.add_parser("classify", help="Classify the labelled sample with a version (default: the active one).")
    classify_parser.add_argument("--version", type=int, default=None)
    classify_parser.set_defaults(handler=handle_classify)
    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate saved classifications of a version.")
    evaluate_parser.add_argument("--version", type=int, default=None)
    evaluate_parser.set_defaults(handler=handle_evaluate)
    subparsers.add_parser("improve", help="Find taxonomy issues and save LLM proposals as a pending change set.").set_defaults(handler=handle_improve)
    show_parser = subparsers.add_parser("show-change-set", help="Print a change set.")
    show_parser.add_argument("--change-set", required=True)
    show_parser.set_defaults(handler=handle_show_change_set)
    review_parser = subparsers.add_parser("review", help="Approve or reject proposals.")
    review_parser.add_argument("--change-set", required=True)
    review_parser.add_argument("--reviewer", required=True)
    review_parser.add_argument("--approve", nargs="*", default=[])
    review_parser.add_argument("--reject", nargs="*", default=[])
    review_parser.add_argument("--approve-all", action="store_true")
    review_parser.add_argument("--note", default=None)
    review_parser.set_defaults(handler=handle_review)
    apply_parser = subparsers.add_parser("apply", help="Apply a reviewed change set as a new version.")
    apply_parser.add_argument("--change-set", required=True)
    apply_parser.add_argument("--reviewer", required=True)
    apply_parser.set_defaults(handler=handle_apply)
    discard_parser = subparsers.add_parser("discard", help="Close a pending change set without applying it.")
    discard_parser.add_argument("--change-set", required=True)
    discard_parser.add_argument("--reviewer", required=True)
    discard_parser.set_defaults(handler=handle_discard)
    rollback_parser = subparsers.add_parser("rollback", help="Make an earlier version active.")
    rollback_parser.add_argument("--to-version", type=int, required=True)
    rollback_parser.add_argument("--reviewer", required=True)
    rollback_parser.add_argument("--reason", required=True)
    rollback_parser.set_defaults(handler=handle_rollback)
    subparsers.add_parser("changelog", help="Print the taxonomy change log.").set_defaults(handler=handle_changelog)


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser with every command."""
    parser = argparse.ArgumentParser(prog="catalog-ml", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_taxonomy_commands(subparsers)
    add_recommender_commands(subparsers)
    return parser


def main(argument_list: list[str] | None = None) -> None:
    """Parse arguments, configure logging and seeds, and run the chosen command."""
    arguments = build_argument_parser().parse_args(argument_list)
    settings = get_settings()
    configure_logging(settings.log_level)
    set_global_random_seed(settings.random_seed)
    arguments.handler(arguments, settings)


if __name__ == "__main__":
    main()
