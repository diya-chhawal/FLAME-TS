from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = PROJECT_ROOT / "reports/phase3_pseudolabels/full/metadata.csv"
DEFAULT_MANIFEST = PROJECT_ROOT / "reports/phase3_split/split_manifest.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/pseudolabel_quality_review"
ALLOWED_SPLITS = ("train", "validation")
EXPECTED_IMAGE_SIZE = (640, 512)
CSV_FIELDS = (
    "sample_id",
    "split",
    "image_width_px",
    "image_height_px",
    "image_pixels",
    "thermal_candidate_pixels",
    "sam_pixels",
    "sam_area_percent",
    "thermal_candidate_area_percent",
    "sam_to_thermal_area_ratio",
    "thermal_bbox_width_px",
    "thermal_bbox_height_px",
    "sam_bbox_width_px",
    "sam_bbox_height_px",
    "thermal_empty",
    "sam_empty",
    "sam_retains_under_10pct",
    "sam_area_under_0_1pct",
    "thermal_nonempty_sam_empty",
)
SUMMARY_METRICS = (
    "thermal_candidate_pixels",
    "sam_pixels",
    "sam_area_percent",
    "thermal_candidate_area_percent",
    "sam_to_thermal_area_ratio",
    "thermal_bbox_width_px",
    "thermal_bbox_height_px",
    "sam_bbox_width_px",
    "sam_bbox_height_px",
)
FLAG_NAMES = {
    "sam_retains_under_10pct": "sam_retains_less_than_10_percent_of_thermal",
    "sam_area_under_0_1pct": "sam_area_below_0_1_percent_of_image",
    "thermal_nonempty_sam_empty": "thermal_nonempty_but_sam_empty",
}


@dataclass(frozen=True)
class SampleFiles:
    sample_id: str
    split: str
    rgb_path: Path
    thermal_candidate_path: Path
    sam_mask_path: Path
    image_width: int
    image_height: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure existing Fire thermal-candidate and SAM masks in train and "
            "validation. Test samples are excluded."
        )
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sample_key(row: dict[str, str]) -> tuple[str, str]:
    return row["label"], row["stem"]


def successful_fire_rows(
    metadata_rows: Sequence[dict[str, str]],
    manifest_rows: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    split_by_key: dict[tuple[str, str], str] = {}
    for row in manifest_rows:
        key = sample_key(row)
        if key in split_by_key:
            raise ValueError(f"Duplicate sample in split manifest: {key}")
        split_by_key[key] = row["split"]

    selected: list[dict[str, str]] = []
    seen_metadata: set[tuple[str, str]] = set()
    for row in metadata_rows:
        key = sample_key(row)
        if key in seen_metadata:
            raise ValueError(f"Duplicate sample in pseudo-label metadata: {key}")
        seen_metadata.add(key)

        if row["label"] != "Fire" or row["status"] != "success" or row["sam_run"] != "True":
            continue

        manifest_split = split_by_key.get(key)
        if manifest_split is None:
            raise ValueError(f"Fire sample is missing from split manifest: {key}")
        if row["split"] != manifest_split:
            raise ValueError(
                f"Split mismatch for {key}: metadata={row['split']}, "
                f"manifest={manifest_split}"
            )
        if manifest_split in ALLOWED_SPLITS:
            selected.append(dict(row))

    return selected


def validate_sample_dimensions(
    rows: Sequence[dict[str, str]],
) -> list[SampleFiles]:
    prepared: list[SampleFiles] = []
    common_size: tuple[int, int] | None = None
    for row in rows:
        sam_mask_path = resolve_path(Path(row["mask_path"]))
        thermal_candidate_path = sam_mask_path.with_name(
            f"{sam_mask_path.stem}_thermal_candidate.png"
        )
        rgb_path = resolve_path(Path(row["rgb_source"]))
        for path in (rgb_path, thermal_candidate_path, sam_mask_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required image or mask is missing: {path}")

        with Image.open(rgb_path) as image:
            rgb_size = image.size
        with Image.open(thermal_candidate_path) as image:
            thermal_size = image.size
        with Image.open(sam_mask_path) as image:
            sam_size = image.size

        if rgb_size != thermal_size or rgb_size != sam_size:
            raise ValueError(
                f"Image dimensions differ for {row['stem']} ({row['split']}): "
                f"RGB={rgb_size}, thermal candidate={thermal_size}, SAM={sam_size}"
            )
        if rgb_size != EXPECTED_IMAGE_SIZE:
            raise ValueError(
                f"Unexpected dimensions for {row['stem']} ({row['split']}): "
                f"expected {EXPECTED_IMAGE_SIZE}, found {rgb_size}"
            )
        if common_size is not None and rgb_size != common_size:
            raise ValueError(
                f"Image dimensions are inconsistent across samples: "
                f"{common_size} versus {rgb_size} at {row['stem']}"
            )
        common_size = rgb_size
        prepared.append(
            SampleFiles(
                sample_id=row["stem"],
                split=row["split"],
                rgb_path=rgb_path,
                thermal_candidate_path=thermal_candidate_path,
                sam_mask_path=sam_mask_path,
                image_width=rgb_size[0],
                image_height=rgb_size[1],
            )
        )
    return prepared


def mask_bbox_dimensions(mask: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return 0, 0
    return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def calculate_sample_statistics(
    sample_id: str,
    split: str,
    image_size: tuple[int, int],
    thermal_mask: np.ndarray,
    sam_mask: np.ndarray,
) -> dict[str, str | int | float | bool | None]:
    image_width, image_height = image_size
    expected_shape = (image_height, image_width)
    if thermal_mask.shape != expected_shape or sam_mask.shape != expected_shape:
        raise ValueError(
            f"Mask dimensions differ for {sample_id} ({split}): "
            f"expected {expected_shape}, thermal={thermal_mask.shape}, SAM={sam_mask.shape}"
        )

    thermal_pixels = int(np.count_nonzero(thermal_mask))
    sam_pixels = int(np.count_nonzero(sam_mask))
    image_pixels = image_width * image_height
    thermal_empty = thermal_pixels == 0
    sam_empty = sam_pixels == 0
    ratio = sam_pixels / thermal_pixels if thermal_pixels else None
    thermal_bbox_width, thermal_bbox_height = mask_bbox_dimensions(thermal_mask)
    sam_bbox_width, sam_bbox_height = mask_bbox_dimensions(sam_mask)
    sam_area_percent = sam_pixels / image_pixels * 100
    thermal_area_percent = thermal_pixels / image_pixels * 100
    retains_under_10pct = ratio is not None and ratio < 0.1
    sam_area_under_0_1pct = sam_area_percent < 0.1
    thermal_nonempty_sam_empty = not thermal_empty and sam_empty

    return {
        "sample_id": sample_id,
        "split": split,
        "image_width_px": image_width,
        "image_height_px": image_height,
        "image_pixels": image_pixels,
        "thermal_candidate_pixels": thermal_pixels,
        "sam_pixels": sam_pixels,
        "sam_area_percent": sam_area_percent,
        "thermal_candidate_area_percent": thermal_area_percent,
        "sam_to_thermal_area_ratio": ratio,
        "thermal_bbox_width_px": thermal_bbox_width,
        "thermal_bbox_height_px": thermal_bbox_height,
        "sam_bbox_width_px": sam_bbox_width,
        "sam_bbox_height_px": sam_bbox_height,
        "thermal_empty": thermal_empty,
        "sam_empty": sam_empty,
        "sam_retains_under_10pct": retains_under_10pct,
        "sam_area_under_0_1pct": sam_area_under_0_1pct,
        "thermal_nonempty_sam_empty": thermal_nonempty_sam_empty,
    }


def measure_samples(samples: Sequence[SampleFiles]) -> list[dict[str, str | int | float | bool | None]]:
    results = []
    for sample in samples:
        with Image.open(sample.thermal_candidate_path) as image:
            thermal_mask = np.asarray(image.convert("L")) > 0
        with Image.open(sample.sam_mask_path) as image:
            sam_mask = np.asarray(image.convert("L")) > 0
        results.append(
            calculate_sample_statistics(
                sample.sample_id,
                sample.split,
                (sample.image_width, sample.image_height),
                thermal_mask,
                sam_mask,
            )
        )
    return results


def numeric_summary(
    rows: Sequence[dict[str, str | int | float | bool | None]],
    field: str,
) -> dict[str, int | float | None]:
    values = [
        float(row[field])
        for row in rows
        if row[field] is not None
    ]
    if not values:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "min": min(values),
        "max": max(values),
    }


def summarize_rows(
    rows: Sequence[dict[str, str | int | float | bool | None]],
) -> dict[str, object]:
    sample_count = len(rows)
    first = rows[0] if rows else None
    thermal_pixels = sum(int(row["thermal_candidate_pixels"]) for row in rows)
    sam_pixels = sum(int(row["sam_pixels"]) for row in rows)
    return {
        "sample_count": sample_count,
        "image_dimensions_px": (
            {"width": first["image_width_px"], "height": first["image_height_px"]}
            if first
            else None
        ),
        "aggregate_sam_to_thermal_area_ratio": (
            sam_pixels / thermal_pixels if thermal_pixels else None
        ),
        "measurements": {
            field: numeric_summary(rows, field) for field in SUMMARY_METRICS
        },
        "empty_masks": {
            "thermal_candidate_empty": sum(bool(row["thermal_empty"]) for row in rows),
            "sam_empty": sum(bool(row["sam_empty"]) for row in rows),
            "thermal_nonempty_but_sam_empty": sum(
                bool(row["thermal_nonempty_sam_empty"]) for row in rows
            ),
        },
        "flag_counts": {
            flag: sum(bool(row[flag]) for row in rows)
            for flag in FLAG_NAMES
        },
    }


def build_summary(
    rows: Sequence[dict[str, str | int | float | bool | None]],
    metadata_path: Path,
    manifest_path: Path,
) -> dict[str, object]:
    by_split = {
        split: summarize_rows([row for row in rows if row["split"] == split])
        for split in ALLOWED_SPLITS
    }
    flagged_samples = {
        summary_name: [
            {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "sam_to_thermal_area_ratio": row["sam_to_thermal_area_ratio"],
                "sam_area_percent": row["sam_area_percent"],
            }
            for row in rows
            if bool(row[flag])
        ]
        for flag, summary_name in FLAG_NAMES.items()
    }
    flagged_by_split = {
        summary_name: {
            split: [
                sample
                for sample in flagged_samples[summary_name]
                if sample["split"] == split
            ]
            for split in ALLOWED_SPLITS
        }
        for summary_name in FLAG_NAMES.values()
    }
    return {
        "metadata": str(metadata_path),
        "split_manifest": str(manifest_path),
        "included_splits": list(ALLOWED_SPLITS),
        "excluded_splits": ["test"],
        "selection": "Fire samples with successful SAM masks, split verified against the split manifest.",
        "overall": summarize_rows(rows),
        "by_split": by_split,
        "flagged_samples": flagged_samples,
        "flagged_samples_by_split": flagged_by_split,
    }


def write_statistics_csv(
    rows: Sequence[dict[str, str | int | float | bool | None]],
    output_path: Path,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: (
                        "" if row[field] is None
                        else row[field]
                    )
                    for field in CSV_FIELDS
                }
            )


def write_histogram(
    rows: Sequence[dict[str, str | int | float | bool | None]],
    output_path: Path,
) -> None:
    thermal = [float(row["thermal_candidate_area_percent"]) for row in rows]
    sam = [float(row["sam_area_percent"]) for row in rows]
    positive = [value for value in thermal + sam if value > 0]

    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    if positive:
        lower = min(positive)
        upper = max(positive)
        if lower == upper:
            lower = max(lower / 2, np.finfo(float).tiny)
            upper *= 2
        bins = np.geomspace(lower, upper, 36)
        axis.hist(
            [value for value in thermal if value > 0],
            bins=bins,
            histtype="step",
            linewidth=2,
            label="Thermal candidate",
        )
        axis.hist(
            [value for value in sam if value > 0],
            bins=bins,
            histtype="step",
            linewidth=2,
            label="SAM pseudo-label",
        )
        axis.set_xscale("log")
    else:
        axis.hist([thermal, sam], bins=10, histtype="step", linewidth=2,
                  label=("Thermal candidate", "SAM pseudo-label"))

    thermal_empty = sum(value == 0 for value in thermal)
    sam_empty = sum(value == 0 for value in sam)
    axis.text(
        0.02,
        0.98,
        f"Zero-area masks: thermal={thermal_empty}, SAM={sam_empty}",
        transform=axis.transAxes,
        va="top",
    )
    axis.set_title("Thermal Candidate vs. SAM Pseudo-label Area")
    axis.set_xlabel("Foreground area (% of image; log scale for nonempty masks)")
    axis.set_ylabel("Number of samples")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    metadata_path = resolve_path(args.metadata)
    manifest_path = resolve_path(args.manifest)
    output_dir = resolve_path(args.output_dir)
    for input_path in (metadata_path, manifest_path):
        if not input_path.is_file():
            raise FileNotFoundError(input_path)

    metadata_rows = read_csv(metadata_path)
    manifest_rows = read_csv(manifest_path)
    selected_rows = successful_fire_rows(metadata_rows, manifest_rows)
    if not selected_rows:
        raise ValueError("No successful Fire samples found in train/validation.")

    samples = validate_sample_dimensions(selected_rows)
    results = measure_samples(samples)
    results.sort(key=lambda row: (str(row["split"]), str(row["sample_id"])))

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "area_statistics.csv"
    json_path = output_dir / "area_summary.json"
    histogram_path = output_dir / "area_histogram.png"
    write_statistics_csv(results, csv_path)
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(
            build_summary(results, metadata_path, manifest_path),
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
    write_histogram(results, histogram_path)

    print(f"Analyzed {len(results)} successful Fire samples in train/validation.")
    print(f"All RGB and mask dimensions validated as {EXPECTED_IMAGE_SIZE[0]}x{EXPECTED_IMAGE_SIZE[1]}.")
    print(f"Per-sample statistics: {csv_path}")
    print(f"Split summaries and flagged samples: {json_path}")
    print(f"Area histogram: {histogram_path}")


if __name__ == "__main__":
    main()
