"""Write evaluation reports as JSON (for machines) and Markdown (for people)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

from catalog_ml.common.data_loading import write_json
from catalog_ml.evaluation.classification_metrics import ClassificationReport

if TYPE_CHECKING:
    from catalog_ml.improvement.reclassification import ReclassificationComparison


def format_percentage(value: float | None) -> str:
    """Format a 0-1 value as a percentage with one decimal."""
    return "n/a" if value is None else f"{value * 100:.1f}%"


def render_stated_confidence_rows(report: ClassificationReport) -> list[str]:
    """Rows comparing the confidence the model wrote with the confidence that was used."""
    comparison = report.stated_confidence_comparison
    if comparison is None:
        return []
    return [
        f"| Model's written confidence: mean | {comparison.mean_confidence:.3f} |",
        f"| Model's written confidence: expected calibration error | {comparison.expected_calibration_error:.3f} |",
        f"| Model's written confidence: Brier score | {comparison.brier_score:.3f} |",
    ]


def render_classification_report_markdown(report: ClassificationReport, model_name: str) -> str:
    """Render a classification report as Markdown."""
    lines = [
        f"# Classification report: taxonomy version {report.taxonomy_version_number}",
        "",
        f"Model: `{model_name}`. Products: {report.product_count}, of which {report.labelled_product_count} have a category in the seed taxonomy "
        f"and {report.gap_products.gap_product_count} have none (gap products).",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Accuracy on labelled products (exact, or a new child of the label) | {format_percentage(report.accuracy)} |",
        f"| Parent-level accuracy | {format_percentage(report.parent_level_accuracy)} |",
        f"| Top-level accuracy | {format_percentage(report.top_level_accuracy)} |",
        f"| 'No category' precision | {format_percentage(report.no_category_precision)} |",
        f"| 'No category' recall | {format_percentage(report.no_category_recall)} |",
        f"| Fallback rate (model errors) | {format_percentage(report.fallback_rate)} |",
        f"| Mean confidence (labelled products) | {report.mean_confidence:.3f} |",
        f"| Expected calibration error (10 bins) | {report.expected_calibration_error:.3f} |",
        f"| Brier score | {report.brier_score:.3f} |",
        *render_stated_confidence_rows(report),
        "",
        "## Gap products (no fitting category in the seed taxonomy)",
        "",
        "| Outcome | Products |",
        "| --- | ---: |",
        f"| Left unplaced | {report.gap_products.left_unplaced} |",
        f"| Placed in a category added by an approved change | {report.gap_products.placed_in_new_category} |",
        f"| Forced into an existing category | {report.gap_products.placed_in_existing_category} |",
        "",
        "## Per category",
        "",
        "| Category | Support | Predicted | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for category_metrics in report.per_category:
        lines.append(
            f"| {category_metrics.category_name} (`{category_metrics.category_id}`) | {category_metrics.support} | {category_metrics.predicted_count} | "
            f"{format_percentage(category_metrics.precision)} | {format_percentage(category_metrics.recall)} | {format_percentage(category_metrics.f1)} |"
        )
    lines += ["", "## Calibration", "", "| Confidence bin | Count | Mean confidence | Accuracy |", "| --- | ---: | ---: | ---: |"]
    for calibration_bin in report.calibration_bins:
        if calibration_bin.count == 0:
            continue
        lines.append(
            f"| {calibration_bin.lower_bound:.1f}-{calibration_bin.upper_bound:.1f} | {calibration_bin.count} | "
            f"{calibration_bin.mean_confidence:.3f} | {format_percentage(calibration_bin.accuracy)} |"
        )
    return "\n".join(lines) + "\n"


def render_reclassification_markdown(comparison: ReclassificationComparison) -> str:
    """Render a before/after re-classification comparison as Markdown."""
    lines = [
        f"# Re-classification: version {comparison.version_before} -> version {comparison.version_after}",
        "",
        f"- Products re-classified (affected by the change): {comparison.reclassified_product_count}",
        f"- Products whose category changed: {comparison.changed_category_count}",
        f"- Newly placed (no category before, a category after): {comparison.newly_placed_count}",
        f"- Newly unplaced (a category before, none after): {comparison.newly_unplaced_count}",
        "",
        "## Products per category",
        "",
        "| Category | Before | After |",
        "| --- | ---: | ---: |",
    ]
    all_categories = sorted(set(comparison.category_counts_before) | set(comparison.category_counts_after))
    for category in all_categories:
        lines.append(f"| {category} | {comparison.category_counts_before.get(category, 0)} | {comparison.category_counts_after.get(category, 0)} |")
    lines += ["", "## Products that moved", "", "| Product | Before | After |", "| --- | --- | --- |"]
    for move in comparison.moves:
        lines.append(f"| {move.title} | {move.category_before or 'No category'} | {move.category_after or 'No category'} |")
    return "\n".join(lines) + "\n"


def write_report_files(report: BaseModel, markdown_text: str, output_directory: Path, file_stem: str) -> tuple[Path, Path]:
    """Write <stem>.json and <stem>.md into a folder and return both paths."""
    json_path = output_directory / f"{file_stem}.json"
    markdown_path = output_directory / f"{file_stem}.md"
    write_json(json_path, report)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown_text, encoding="utf-8")
    return json_path, markdown_path
