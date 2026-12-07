from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = PROJECT_ROOT / "reports/phase3_pseudolabels/full/metadata.csv"
DEFAULT_MANIFEST = PROJECT_ROOT / "reports/phase3_split/split_manifest.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/pseudolabel_quality_review"
ALLOWED_SPLITS = ("train", "validation")
CSV_FIELDS = (
    "sample_id",
    "split",
    "foreground_percent",
    "thermal_candidate_percent",
    "sam_predicted_iou",
)
PANEL_LABELS = (
    "Original RGB",
    "Thermal candidate",
    "SAM pseudo-label",
    "RGB + SAM overlay",
)
TILE_SIZE = (250, 200)
MARGIN = 14
PANEL_GAP = 12
HEADER_HEIGHT = 28
PANEL_LABEL_HEIGHT = 22
ROW_GAP = 14


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a visual contact sheet from existing Fire pseudo-labels. "
            "Test-split samples are never eligible."
        )
    )
    parser.add_argument("--reference-sample", default="00282")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=ALLOWED_SPLITS,
        default=list(ALLOWED_SPLITS),
        help="Eligible splits to review; test is intentionally unavailable.",
    )
    parser.add_argument("--min-percent", type=float)
    parser.add_argument("--max-percent", type=float)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _sample_key(row: dict[str, str]) -> tuple[str, str]:
    return row["label"], row["stem"]


def select_samples(
    metadata_rows: Sequence[dict[str, str]],
    manifest_rows: Sequence[dict[str, str]],
    reference_sample: str,
    count: int,
    splits: Sequence[str],
    min_percent: float | None = None,
    max_percent: float | None = None,
) -> list[dict[str, str | float]]:
    split_by_key: dict[tuple[str, str], str] = {}
    for row in manifest_rows:
        key = _sample_key(row)
        if key in split_by_key:
            raise ValueError(f"Duplicate sample in split manifest: {key}")
        split_by_key[key] = row["split"]

    eligible: list[dict[str, str | float]] = []
    seen_metadata: set[tuple[str, str]] = set()
    for row in metadata_rows:
        key = _sample_key(row)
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
        if manifest_split not in ALLOWED_SPLITS:
            continue

        try:
            foreground_percent = float(row["sam_mask_area_percent"])
            thermal_percent = float(row["thermal_candidate_percent"])
            predicted_iou = float(row["sam_predicted_iou"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"Invalid numeric metadata for {key}") from error
        if not all(math.isfinite(value) for value in (foreground_percent, thermal_percent, predicted_iou)):
            raise ValueError(f"Non-finite numeric metadata for {key}")

        sample = dict(row)
        sample["sample_id"] = row["stem"]
        sample["split"] = manifest_split
        sample["foreground_percent"] = foreground_percent
        sample["thermal_candidate_percent"] = thermal_percent
        sample["sam_predicted_iou"] = predicted_iou
        eligible.append(sample)

    reference_matches = [
        sample for sample in eligible if sample["sample_id"] == reference_sample
    ]
    if not reference_matches:
        raise ValueError(
            f"Reference Fire sample {reference_sample} has no successful pseudo-label "
            "in train/validation."
        )
    if len(reference_matches) > 1:
        raise ValueError(f"Reference sample ID is ambiguous: {reference_sample}")
    reference_percent = float(reference_matches[0]["foreground_percent"])

    if count < 1:
        raise ValueError("--count must be positive")
    if min_percent is not None and min_percent < 0:
        raise ValueError("--min-percent must be non-negative")
    if max_percent is not None and max_percent > 100:
        raise ValueError("--max-percent must be at most 100")
    if min_percent is not None and max_percent is not None and min_percent > max_percent:
        raise ValueError("--min-percent must not exceed --max-percent")
    requested_splits = set(splits)
    if not requested_splits or not requested_splits.issubset(ALLOWED_SPLITS):
        raise ValueError("Only train and validation splits may be selected.")

    candidates = [
        sample
        for sample in eligible
        if sample["split"] in requested_splits
        and (min_percent is None or float(sample["foreground_percent"]) >= min_percent)
        and (max_percent is None or float(sample["foreground_percent"]) <= max_percent)
    ]
    candidates.sort(
        key=lambda sample: (
            abs(float(sample["foreground_percent"]) - reference_percent),
            str(sample["sample_id"]),
        )
    )
    if not candidates:
        raise ValueError("No Fire samples match the requested split and area range.")
    return candidates[:count]


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    windows_dir = Path(os.environ.get("WINDIR", "C:/Windows"))
    font_name = "arialbd.ttf" if bold else "arial.ttf"
    font_path = windows_dir / "Fonts" / font_name
    try:
        return ImageFont.truetype(str(font_path), size=size)
    except OSError:
        return ImageFont.load_default()


def _load_panel_images(sample: dict[str, str | float]) -> list[Image.Image]:
    rgb_path = resolve_path(Path(str(sample["rgb_source"])))
    mask_path = resolve_path(Path(str(sample["mask_path"])))
    candidate_path = mask_path.with_name(f"{mask_path.stem}_thermal_candidate.png")
    for path in (rgb_path, candidate_path, mask_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required review image is missing: {path}")

    with Image.open(rgb_path) as source:
        rgb = source.convert("RGB")
    with Image.open(candidate_path) as source:
        candidate = source.convert("L")
    with Image.open(mask_path) as source:
        sam_mask = source.convert("L")

    if rgb.size != candidate.size or rgb.size != sam_mask.size:
        raise ValueError(
            f"Image/mask dimensions differ for sample {sample['sample_id']}: "
            f"RGB={rgb.size}, candidate={candidate.size}, SAM={sam_mask.size}"
        )

    red = Image.new("RGB", rgb.size, (255, 0, 0))
    overlay = Image.blend(rgb, Image.composite(red, rgb, sam_mask), 0.45)
    return [rgb, candidate.convert("RGB"), sam_mask.convert("RGB"), overlay]


def create_contact_sheet(
    samples: Sequence[dict[str, str | float]],
    output_path: Path,
) -> None:
    if not samples:
        raise ValueError("Cannot create a contact sheet with no samples.")

    tile_width, tile_height = TILE_SIZE
    sheet_width = 2 * MARGIN + 4 * tile_width + 3 * PANEL_GAP
    row_height = HEADER_HEIGHT + PANEL_LABEL_HEIGHT + tile_height + ROW_GAP
    sheet_height = 2 * MARGIN + len(samples) * row_height
    sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
    draw = ImageDraw.Draw(sheet)
    header_font = _load_font(16, bold=True)
    panel_font = _load_font(13)

    for row_index, sample in enumerate(samples):
        row_top = MARGIN + row_index * row_height
        sample_id = str(sample["sample_id"])
        header = (
            f"{sample_id}  |  {float(sample['foreground_percent']):.6f}%  "
            f"|  {sample['split']}"
        )
        draw.text((MARGIN, row_top), header, fill="black", font=header_font)

        panels = _load_panel_images(sample)
        for panel_index, (panel, label) in enumerate(zip(panels, PANEL_LABELS)):
            left = MARGIN + panel_index * (tile_width + PANEL_GAP)
            label_top = row_top + HEADER_HEIGHT
            bounds = draw.textbbox((0, 0), label, font=panel_font)
            label_width = bounds[2] - bounds[0]
            draw.text(
                (left + (tile_width - label_width) // 2, label_top),
                label,
                fill="black",
                font=panel_font,
            )
            resized = panel.resize(TILE_SIZE, Image.Resampling.LANCZOS)
            sheet.paste(resized, (left, label_top + PANEL_LABEL_HEIGHT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def write_sample_csv(samples: Sequence[dict[str, str | float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "sample_id": sample["sample_id"],
                    "split": sample["split"],
                    "foreground_percent": f"{float(sample['foreground_percent']):.12g}",
                    "thermal_candidate_percent": (
                        f"{float(sample['thermal_candidate_percent']):.12g}"
                    ),
                    "sam_predicted_iou": f"{float(sample['sam_predicted_iou']):.12g}",
                }
            )


def main() -> None:
    args = parse_args()
    metadata_path = resolve_path(args.metadata)
    manifest_path = resolve_path(args.manifest)
    output_dir = resolve_path(args.output_dir)
    for input_path in (metadata_path, manifest_path):
        if not input_path.is_file():
            raise FileNotFoundError(input_path)

    samples = select_samples(
        read_csv(metadata_path),
        read_csv(manifest_path),
        reference_sample=args.reference_sample,
        count=args.count,
        splits=args.splits,
        min_percent=args.min_percent,
        max_percent=args.max_percent,
    )
    create_contact_sheet(samples, output_dir / "contact_sheet.png")
    write_sample_csv(samples, output_dir / "samples.csv")
    print(f"Selected {len(samples)} Fire samples from train/validation only.")
    print(f"Contact sheet: {output_dir / 'contact_sheet.png'}")
    print(f"Sample metrics: {output_dir / 'samples.csv'}")


if __name__ == "__main__":
    main()
