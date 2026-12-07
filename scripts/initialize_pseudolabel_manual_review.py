from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = (
    PROJECT_ROOT
    / "reports/pseudolabel_quality_review/flagged_samples/reviewed_samples.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/pseudolabel_quality_review/manual_review"
TARGET_FLAG_CATEGORY = "overlap_both_flags"
ALLOWED_SPLITS = ("train", "validation")
DECISION_CATEGORIES = (
    "GOOD_MASK",
    "UNDER_SEGMENTED",
    "FALSE_POSITIVE",
    "UNCERTAIN",
    "SMOKE_DOMINATED",
)
REVIEW_CATEGORIES = (*DECISION_CATEGORIES, "UNREVIEWED")
EXPECTED_SAMPLE_COUNT = 15
CSV_FIELDS = (
    "sample_id",
    "split",
    "sam_area_percent",
    "thermal_area_percent",
    "retention_percent",
    "preliminary_observation",
    "review_category",
    "reviewer_notes",
    "correction_required",
)
SPLIT_ORDER = {"train": 0, "validation": 1}
PRELIMINARY_OBSERVATIONS = {
    "00074": "Possible under-segmentation; smoke obscures flame boundaries",
    "00106": "Uncertain; possible small localized fire region",
    "00233": "Smoke-dominated; visible flames cannot be confidently identified",
    "00255": "Possible under-segmentation; dense smoke obscures fire",
    "00279": "Possible under-segmentation; flame extent unclear",
    "00294": "Uncertain; thermal candidates exceed the small SAM region",
    "00364": "Possible under-segmentation; smoke obscures burning area",
    "00370": "Uncertain; visible flame extent unclear",
    "00387": "Possible under-segmentation; small localized region",
    "00395": "Possible under-segmentation; large thermal candidate region but smoke-obscured RGB",
    "00493": "Uncertain; visible flame boundaries unclear",
    "00510": "Possible thermal false positives around burned ground",
    "00548": "Possible thermal false positives; heavily smoke-dominated",
    "00570": "Possible under-segmentation; small localized region",
    "00175": "Possible under-segmentation; potential visible flame near tree base",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Initialize or refresh the human-review annotations for the 15 "
            "overlap_both_flags pseudo-labels."
        )
    )
    parser.add_argument("--source-csv", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--refresh-summary",
        action="store_true",
        help="Recount existing reviewer decisions without changing the annotation CSV.",
    )
    mode.add_argument(
        "--apply-provisional-observations",
        action="store_true",
        help="Add the supplied provisional observations without assigning review decisions.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _is_true(value: str, field: str, sample_id: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Invalid {field} value for sample {sample_id}: {value!r}")
    return normalized == "true"


def build_initial_review_rows(
    source_rows: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    seen: set[str] = set()
    for source in source_rows:
        if source["flag_category"] != TARGET_FLAG_CATEGORY:
            continue

        sample_id = source["sample_id"]
        split = source["split"]
        if sample_id in seen:
            raise ValueError(f"Duplicate overlap sample in source CSV: {sample_id}")
        seen.add(sample_id)
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Unsupported split for overlap sample {sample_id}: {split}")
        if not _is_true(source["ratio_under_10pct"], "ratio_under_10pct", sample_id):
            raise ValueError(f"Overlap sample {sample_id} is missing the ratio flag.")
        if not _is_true(source["sam_area_under_0_1pct"], "sam_area_under_0_1pct", sample_id):
            raise ValueError(f"Overlap sample {sample_id} is missing the SAM area flag.")

        retention_ratio = float(source["sam_to_thermal_area_ratio"])
        selected.append(
            {
                "sample_id": sample_id,
                "split": split,
                "sam_area_percent": f"{float(source['sam_area_percent']):.12g}",
                "thermal_area_percent": (
                    f"{float(source['thermal_candidate_percent']):.12g}"
                ),
                "retention_percent": f"{retention_ratio * 100:.12g}",
                "preliminary_observation": "",
                "review_category": "UNREVIEWED",
                "reviewer_notes": "",
                "correction_required": "",
            }
        )

    selected.sort(key=lambda row: (SPLIT_ORDER[row["split"]], row["sample_id"]))
    if len(selected) != EXPECTED_SAMPLE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLE_COUNT} overlap samples, found {len(selected)}."
        )
    return selected


def validate_annotation_rows(
    annotation_rows: Sequence[dict[str, str]],
    expected_rows: Sequence[dict[str, str]],
) -> None:
    expected_by_id = {row["sample_id"]: row for row in expected_rows}
    seen: set[str] = set()
    for row in annotation_rows:
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise ValueError(f"Duplicate sample in review annotations: {sample_id}")
        seen.add(sample_id)
        expected = expected_by_id.get(sample_id)
        if expected is None:
            raise ValueError(f"Unexpected sample in review annotations: {sample_id}")
        if row["split"] not in ALLOWED_SPLITS or row["split"] != expected["split"]:
            raise ValueError(f"Invalid or changed split for sample {sample_id}: {row['split']}")
        if row["review_category"] not in REVIEW_CATEGORIES:
            raise ValueError(
                f"Invalid review category for {sample_id}: {row['review_category']}"
            )
        correction = row["correction_required"].strip().lower()
        if correction not in {"", "true", "false"}:
            raise ValueError(
                f"correction_required must be blank, true, or false for {sample_id}."
            )

    if seen != set(expected_by_id):
        missing = sorted(set(expected_by_id) - seen)
        raise ValueError(f"Review annotations are missing samples: {missing}")


def apply_preliminary_observations(
    annotation_rows: Sequence[dict[str, str]],
    expected_rows: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    validate_annotation_rows(annotation_rows, expected_rows)
    if set(PRELIMINARY_OBSERVATIONS) != {row["sample_id"] for row in expected_rows}:
        raise ValueError("Provisional observation IDs do not match the review group.")

    updated = []
    for row in annotation_rows:
        sample_id = row["sample_id"]
        if row["review_category"] != "UNREVIEWED":
            raise ValueError(
                f"Refusing to apply provisional notes after a review decision: {sample_id}"
            )
        if row["correction_required"].strip():
            raise ValueError(
                f"Refusing to apply provisional notes after correction status was set: {sample_id}"
            )
        observation = PRELIMINARY_OBSERVATIONS[sample_id]
        existing_observation = row.get("preliminary_observation", "").strip()
        if existing_observation and existing_observation != observation:
            raise ValueError(
                f"Existing preliminary observation differs for {sample_id}."
            )
        updated_row = dict(row)
        updated_row["preliminary_observation"] = observation
        updated.append(updated_row)
    return updated


def build_summary(annotation_rows: Sequence[dict[str, str]]) -> dict[str, object]:
    category_counts = {
        category: sum(row["review_category"] == category for row in annotation_rows)
        for category in REVIEW_CATEGORIES
    }
    by_split = {
        split: {
            "sample_count": sum(row["split"] == split for row in annotation_rows),
            "preliminary_observation_count": sum(
                row["split"] == split
                and bool(row.get("preliminary_observation", "").strip())
                for row in annotation_rows
            ),
            "review_category_counts": {
                category: sum(
                    row["split"] == split and row["review_category"] == category
                    for row in annotation_rows
                )
                for category in REVIEW_CATEGORIES
            },
        }
        for split in ALLOWED_SPLITS
    }
    reviewed_count = len(annotation_rows) - category_counts["UNREVIEWED"]
    if reviewed_count == 0:
        status = "not_started"
    elif category_counts["UNREVIEWED"] == 0:
        status = "complete"
    else:
        status = "in_progress"
    correction_required_counts = {
        "true": sum(row["correction_required"].strip().lower() == "true" for row in annotation_rows),
        "false": sum(row["correction_required"].strip().lower() == "false" for row in annotation_rows),
        "unreviewed": sum(not row["correction_required"].strip() for row in annotation_rows),
    }
    return {
        "review_status": status,
        "sample_count": len(annotation_rows),
        "reviewed_count": reviewed_count,
        "preliminary_observation_count": sum(
            bool(row.get("preliminary_observation", "").strip())
            for row in annotation_rows
        ),
        "review_category_counts": category_counts,
        "correction_required_counts": correction_required_counts,
        "by_split": by_split,
        "included_splits": list(ALLOWED_SPLITS),
        "excluded_splits": ["test"],
    }


def write_annotations(rows: Sequence[dict[str, str]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(summary: dict[str, object], path: Path) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    args = parse_args()
    source_path = resolve_path(args.source_csv)
    output_dir = resolve_path(args.output_dir)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    annotations_path = output_dir / "review_annotations.csv"
    summary_path = output_dir / "review_summary.json"
    expected_rows = build_initial_review_rows(read_csv(source_path))

    if args.refresh_summary:
        if not annotations_path.is_file():
            raise FileNotFoundError(
                f"Cannot refresh summary before annotations exist: {annotations_path}"
            )
        annotations = read_csv(annotations_path)
        validate_annotation_rows(annotations, expected_rows)
        write_summary(build_summary(annotations), summary_path)
        print(f"Refreshed category counts: {summary_path}")
        return

    if args.apply_provisional_observations:
        if not annotations_path.is_file():
            raise FileNotFoundError(
                f"Cannot apply observations before annotations exist: {annotations_path}"
            )
        annotations = apply_preliminary_observations(
            read_csv(annotations_path),
            expected_rows,
        )
        write_annotations(annotations, annotations_path)
        write_summary(build_summary(annotations), summary_path)
        print(f"Applied provisional observations to {len(annotations)} samples.")
        print(f"Annotations: {annotations_path}")
        print(f"Category counts: {summary_path}")
        return

    if annotations_path.exists() or summary_path.exists():
        raise FileExistsError(
            f"Manual-review outputs already exist in {output_dir}; "
            "use --refresh-summary to recount without overwriting annotations."
        )

    write_annotations(expected_rows, annotations_path)
    write_summary(build_summary(expected_rows), summary_path)
    print(f"Initialized {len(expected_rows)} overlap samples as UNREVIEWED.")
    print(f"Annotations: {annotations_path}")
    print(f"Category counts: {summary_path}")


if __name__ == "__main__":
    main()
