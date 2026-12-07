from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATS = PROJECT_ROOT / "reports/pseudolabel_quality_review/area_statistics.csv"
DEFAULT_SUMMARY = PROJECT_ROOT / "reports/pseudolabel_quality_review/area_summary.json"
DEFAULT_METADATA = PROJECT_ROOT / "reports/phase3_pseudolabels/full/metadata.csv"
DEFAULT_MANIFEST = PROJECT_ROOT / "reports/phase3_split/split_manifest.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/pseudolabel_quality_review/flagged_samples"
ALLOWED_SPLITS = ("train", "validation")
SUMMARY_FLAG_NAMES = {
    "ratio": "sam_retains_less_than_10_percent_of_thermal",
    "area": "sam_area_below_0_1_percent_of_image",
}
PANEL_LABELS = (
    "Original RGB",
    "Thermal candidate mask",
    "SAM pseudo-label",
    "RGB with SAM overlay",
)
SAMPLES_PER_PAGE = 4
SAMPLE_COLUMNS = 2
OUTER_MARGIN = 16
SAMPLE_GAP = 24
PANEL_GAP = 12
HEADER_HEIGHT = 36
PANEL_LABEL_HEIGHT = 24
PANEL_ROW_GAP = 12


@dataclass(frozen=True)
class ReviewSample:
    sample_id: str
    split: str
    sam_area_percent: float
    thermal_candidate_percent: float
    retention_ratio: float | None
    flag_category: str
    rgb_path: Path
    thermal_candidate_path: Path
    sam_mask_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create native-resolution review sheets for samples flagged by the "
            "pseudo-label area diagnostic. Test samples are excluded."
        )
    )
    parser.add_argument("--statistics", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _key(sample_id: str, split: str) -> tuple[str, str]:
    return sample_id, split


def _parse_bool(value: str, field: str, key: tuple[str, str]) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Invalid {field} value for {key}: {value!r}")
    return normalized == "true"


def build_review_groups(
    statistics_rows: Sequence[dict[str, str]],
    summary: dict[str, object],
) -> dict[str, list[dict[str, str | float | None]]]:
    summary_flags = summary.get("flagged_samples")
    if not isinstance(summary_flags, dict):
        raise ValueError("area_summary.json is missing flagged_samples.")

    summary_sets: dict[str, set[tuple[str, str]]] = {}
    for flag_key, summary_name in SUMMARY_FLAG_NAMES.items():
        entries = summary_flags.get(summary_name)
        if not isinstance(entries, list):
            raise ValueError(f"area_summary.json is missing {summary_name}.")
        summary_sets[flag_key] = {
            _key(str(entry["sample_id"]), str(entry["split"]))
            for entry in entries
        }
        if any(split not in ALLOWED_SPLITS for _, split in summary_sets[flag_key]):
            raise ValueError(f"{summary_name} includes a non-development split.")

    rows_by_key: dict[tuple[str, str], dict[str, str]] = {}
    csv_flag_sets = {"ratio": set(), "area": set()}
    for row in statistics_rows:
        key = _key(row["sample_id"], row["split"])
        if key in rows_by_key:
            raise ValueError(f"Duplicate sample in area_statistics.csv: {key}")
        if row["split"] not in ALLOWED_SPLITS:
            raise ValueError(f"Non-development sample in area_statistics.csv: {key}")
        rows_by_key[key] = row
        if _parse_bool(row["sam_retains_under_10pct"], "sam_retains_under_10pct", key):
            csv_flag_sets["ratio"].add(key)
        if _parse_bool(row["sam_area_under_0_1pct"], "sam_area_under_0_1pct", key):
            csv_flag_sets["area"].add(key)

    for flag_key in SUMMARY_FLAG_NAMES:
        if csv_flag_sets[flag_key] != summary_sets[flag_key]:
            raise ValueError(
                f"Flag disagreement between area_statistics.csv and area_summary.json "
                f"for {flag_key}: CSV={len(csv_flag_sets[flag_key])}, "
                f"summary={len(summary_sets[flag_key])}"
            )
        missing_rows = summary_sets[flag_key] - rows_by_key.keys()
        if missing_rows:
            raise ValueError(f"Flagged samples missing from statistics CSV: {sorted(missing_rows)}")

    overlap = summary_sets["ratio"] & summary_sets["area"]
    ratio_only = summary_sets["ratio"] - overlap
    area_only = summary_sets["area"] - overlap
    groups: dict[str, list[dict[str, str | float | None]]] = {
        "overlap_both_flags": [],
        "ratio_only": [],
        "area_only": [],
    }

    for category, keys in (
        ("overlap_both_flags", overlap),
        ("ratio_only", ratio_only),
        ("area_only", area_only),
    ):
        for key in sorted(keys, key=lambda item: (item[1], item[0])):
            row = rows_by_key[key]
            retention = row["sam_to_thermal_area_ratio"]
            groups[category].append(
                {
                    "sample_id": row["sample_id"],
                    "split": row["split"],
                    "sam_area_percent": float(row["sam_area_percent"]),
                    "thermal_candidate_percent": float(row["thermal_candidate_area_percent"]),
                    "retention_ratio": float(retention) if retention.strip() else None,
                    "flag_category": category,
                }
            )
    return groups


def prepare_review_samples(
    groups: dict[str, list[dict[str, str | float | None]]],
    metadata_rows: Sequence[dict[str, str]],
    manifest_rows: Sequence[dict[str, str]],
) -> dict[str, list[ReviewSample]]:
    metadata_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in metadata_rows:
        key = (row["label"], row["stem"], row["split"])
        if key in metadata_by_key:
            raise ValueError(f"Duplicate metadata row for {key}")
        metadata_by_key[key] = row

    split_by_sample: dict[tuple[str, str], str] = {}
    for row in manifest_rows:
        key = (row["label"], row["stem"])
        if key in split_by_sample:
            raise ValueError(f"Duplicate sample in split manifest: {key}")
        split_by_sample[key] = row["split"]

    prepared: dict[str, list[ReviewSample]] = {}
    for category, rows in groups.items():
        prepared[category] = []
        for row in rows:
            sample_id = str(row["sample_id"])
            split = str(row["split"])
            if split not in ALLOWED_SPLITS:
                raise ValueError(f"Test or unsupported split in review group: {sample_id} ({split})")
            manifest_split = split_by_sample.get(("Fire", sample_id))
            if manifest_split != split:
                raise ValueError(
                    f"Split manifest mismatch for {sample_id}: "
                    f"statistics={split}, manifest={manifest_split}"
                )
            metadata = metadata_by_key.get(("Fire", sample_id, split))
            if metadata is None:
                raise ValueError(f"Fire metadata is missing for {sample_id} ({split})")
            if metadata["status"] != "success" or metadata["sam_run"] != "True":
                raise ValueError(f"Sample is not a successful SAM Fire result: {sample_id} ({split})")

            sam_mask_path = resolve_path(Path(metadata["mask_path"]))
            prepared[category].append(
                ReviewSample(
                    sample_id=sample_id,
                    split=split,
                    sam_area_percent=float(row["sam_area_percent"]),
                    thermal_candidate_percent=float(row["thermal_candidate_percent"]),
                    retention_ratio=(
                        float(row["retention_ratio"])
                        if row["retention_ratio"] is not None
                        else None
                    ),
                    flag_category=category,
                    rgb_path=resolve_path(Path(metadata["rgb_source"])),
                    thermal_candidate_path=sam_mask_path.with_name(
                        f"{sam_mask_path.stem}_thermal_candidate.png"
                    ),
                    sam_mask_path=sam_mask_path,
                )
            )
    return prepared


def validate_dimensions(
    groups: dict[str, list[ReviewSample]],
) -> tuple[int, int]:
    common_size: tuple[int, int] | None = None
    for samples in groups.values():
        for sample in samples:
            paths = (
                sample.rgb_path,
                sample.thermal_candidate_path,
                sample.sam_mask_path,
            )
            sizes = []
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(f"Required review image is missing: {path}")
                with Image.open(path) as image:
                    sizes.append(image.size)
            if sizes[0] != sizes[1] or sizes[0] != sizes[2]:
                raise ValueError(
                    f"Image dimensions differ for {sample.sample_id} ({sample.split}): "
                    f"RGB={sizes[0]}, thermal candidate={sizes[1]}, SAM={sizes[2]}"
                )
            if common_size is not None and sizes[0] != common_size:
                raise ValueError(
                    f"Review images have inconsistent dimensions: "
                    f"{common_size} versus {sizes[0]} at {sample.sample_id}"
                )
            common_size = sizes[0]
    if common_size is None:
        raise ValueError("No flagged samples were found for manual review.")
    return common_size


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    windows_dir = Path(os.environ.get("WINDIR", "C:/Windows"))
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(str(windows_dir / "Fonts" / name), size=size)
    except OSError:
        return ImageFont.load_default()


def _panels(sample: ReviewSample) -> list[Image.Image]:
    with Image.open(sample.rgb_path) as source:
        rgb = source.convert("RGB")
    with Image.open(sample.thermal_candidate_path) as source:
        candidate = source.convert("L")
    with Image.open(sample.sam_mask_path) as source:
        sam_mask = source.convert("L")
    overlay = Image.blend(
        rgb,
        Image.composite(Image.new("RGB", rgb.size, (255, 0, 0)), rgb, sam_mask),
        0.45,
    )
    return [rgb, candidate.convert("RGB"), sam_mask.convert("RGB"), overlay]


def _sample_header(sample: ReviewSample) -> str:
    retention = (
        "n/a"
        if sample.retention_ratio is None
        else f"{sample.retention_ratio * 100:.2f}%"
    )
    return (
        f"{sample.sample_id} | {sample.split} | SAM {sample.sam_area_percent:.6f}% "
        f"| thermal {sample.thermal_candidate_percent:.6f}% | retention {retention}"
    )


def create_contact_sheet_page(
    samples: Sequence[ReviewSample],
    output_path: Path,
    image_size: tuple[int, int],
) -> None:
    if not samples:
        raise ValueError("Cannot create an empty contact sheet page.")
    image_width, image_height = image_size
    card_width = 2 * image_width + PANEL_GAP
    card_height = (
        HEADER_HEIGHT
        + 2 * (PANEL_LABEL_HEIGHT + image_height)
        + PANEL_ROW_GAP
    )
    page_width = (
        2 * OUTER_MARGIN
        + SAMPLE_COLUMNS * card_width
        + SAMPLE_GAP
    )
    page_rows = (len(samples) + SAMPLE_COLUMNS - 1) // SAMPLE_COLUMNS
    page_height = (
        2 * OUTER_MARGIN
        + page_rows * card_height
        + max(0, page_rows - 1) * SAMPLE_GAP
    )
    sheet = Image.new("RGB", (page_width, page_height), "white")
    draw = ImageDraw.Draw(sheet)
    header_font = _font(17, bold=True)
    panel_font = _font(15)

    for index, sample in enumerate(samples):
        column = index % SAMPLE_COLUMNS
        row = index // SAMPLE_COLUMNS
        card_left = OUTER_MARGIN + column * (card_width + SAMPLE_GAP)
        card_top = OUTER_MARGIN + row * (card_height + SAMPLE_GAP)
        draw.text(
            (card_left, card_top),
            _sample_header(sample),
            fill="black",
            font=header_font,
        )

        panels = _panels(sample)
        for panel_index, (panel, label) in enumerate(zip(panels, PANEL_LABELS)):
            panel_row, panel_column = divmod(panel_index, 2)
            left = card_left + panel_column * (image_width + PANEL_GAP)
            label_top = card_top + HEADER_HEIGHT + panel_row * (
                PANEL_LABEL_HEIGHT + image_height
            )
            draw.text((left, label_top), label, fill="black", font=panel_font)
            panel_top = label_top + PANEL_LABEL_HEIGHT
            if panel.size != image_size:
                raise ValueError(
                    f"Panel size changed for {sample.sample_id}: "
                    f"expected {image_size}, found {panel.size}"
                )
            sheet.paste(panel, (left, panel_top))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def create_group_contact_sheets(
    groups: dict[str, list[ReviewSample]],
    output_dir: Path,
    image_size: tuple[int, int],
) -> dict[tuple[str, str], str]:
    page_by_sample: dict[tuple[str, str], str] = {}
    for category, samples in groups.items():
        category_dir = output_dir / category
        for offset in range(0, len(samples), SAMPLES_PER_PAGE):
            page_number = offset // SAMPLES_PER_PAGE + 1
            page_name = f"page_{page_number:03d}.png"
            page_samples = samples[offset : offset + SAMPLES_PER_PAGE]
            create_contact_sheet_page(
                page_samples,
                category_dir / page_name,
                image_size,
            )
            relative_page = str(Path(category) / page_name)
            for sample in page_samples:
                page_by_sample[(sample.sample_id, sample.split)] = relative_page
    return page_by_sample


def write_review_csv(
    groups: dict[str, list[ReviewSample]],
    page_by_sample: dict[tuple[str, str], str],
    output_path: Path,
) -> None:
    fields = (
        "sample_id",
        "split",
        "flag_category",
        "sam_area_percent",
        "thermal_candidate_percent",
        "sam_to_thermal_area_ratio",
        "ratio_under_10pct",
        "sam_area_under_0_1pct",
        "contact_sheet_page",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for category, samples in groups.items():
            for sample in samples:
                writer.writerow(
                    {
                        "sample_id": sample.sample_id,
                        "split": sample.split,
                        "flag_category": category,
                        "sam_area_percent": f"{sample.sam_area_percent:.12g}",
                        "thermal_candidate_percent": (
                            f"{sample.thermal_candidate_percent:.12g}"
                        ),
                        "sam_to_thermal_area_ratio": (
                            ""
                            if sample.retention_ratio is None
                            else f"{sample.retention_ratio:.12g}"
                        ),
                        "ratio_under_10pct": category != "area_only",
                        "sam_area_under_0_1pct": category != "ratio_only",
                        "contact_sheet_page": page_by_sample[(sample.sample_id, sample.split)],
                    }
                )


def main() -> None:
    args = parse_args()
    statistics_path = resolve_path(args.statistics)
    summary_path = resolve_path(args.summary)
    metadata_path = resolve_path(args.metadata)
    manifest_path = resolve_path(args.manifest)
    output_dir = resolve_path(args.output_dir)
    for input_path in (statistics_path, summary_path, metadata_path, manifest_path):
        if not input_path.is_file():
            raise FileNotFoundError(input_path)

    review_groups = build_review_groups(read_csv(statistics_path), read_json(summary_path))
    prepared_groups = prepare_review_samples(
        review_groups,
        read_csv(metadata_path),
        read_csv(manifest_path),
    )
    image_size = validate_dimensions(prepared_groups)
    page_by_sample = create_group_contact_sheets(
        prepared_groups,
        output_dir,
        image_size,
    )
    write_review_csv(
        prepared_groups,
        page_by_sample,
        output_dir / "reviewed_samples.csv",
    )

    for category, samples in prepared_groups.items():
        page_count = (len(samples) + SAMPLES_PER_PAGE - 1) // SAMPLES_PER_PAGE
        print(f"{category}: {len(samples)} samples across {page_count} contact sheet page(s)")
    print(f"Reviewed samples CSV: {output_dir / 'reviewed_samples.csv'}")
    print(f"Contact sheet panels use native {image_size[0]}x{image_size[1]} dimensions.")


if __name__ == "__main__":
    main()
