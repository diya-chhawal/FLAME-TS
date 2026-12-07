from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.pidnet import get_pred_model
from scripts.flame3_pidnet_dataset import FLAME3SegmentationDataset


DEFAULT_CHECKPOINT = Path("checkpoints/pidnet_flame3/best.pt")
DEFAULT_MANIFEST = Path("reports/phase3_split/dev_manifest.csv")
DEFAULT_PSEUDOLABEL_DIR = Path("reports/phase3_pseudolabels/full")
DEFAULT_OUTPUT = Path("reports/pidnet_dev_evaluation.json")
DEFAULT_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
VALIDATION_SPLITS = ("dev", "validation")


def parse_thresholds(value: str) -> list[float]:
    try:
        thresholds = [float(item.strip()) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "thresholds must be comma-separated numbers"
        ) from error

    if not thresholds or any(not 0.0 <= item <= 1.0 for item in thresholds):
        raise argparse.ArgumentTypeError(
            "provide one or more thresholds in the range [0, 1]"
        )
    if len(set(thresholds)) != len(thresholds):
        raise argparse.ArgumentTypeError("thresholds must be unique")
    return thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a PIDNet fire threshold using development/validation data only."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--pseudolabel-dir",
        type=Path,
        default=DEFAULT_PSEUDOLABEL_DIR,
    )
    parser.add_argument(
        "--split",
        choices=VALIDATION_SPLITS,
        default="dev",
        help="Validation tag to filter from the manifest; test is not accepted.",
    )
    parser.add_argument(
        "--thresholds",
        type=parse_thresholds,
        default=list(DEFAULT_THRESHOLDS),
        help="Comma-separated candidate thresholds, default: 0.1 through 0.9.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("fire_iou", "fire_dice"),
        default="fire_dice",
        help="Fire-only per-image metric used to select the validation threshold.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    return args


def safe_divide(numerator: int | float, denominator: int | float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


class MetricAccumulator:
    """Accumulate pixel counts and image metrics without rewarding empty pairs."""

    def __init__(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self.no_fire_tp = 0
        self.no_fire_fp = 0
        self.no_fire_fn = 0
        self.no_fire_tn = 0
        self.sample_counts: Counter[str] = Counter()
        self.label_counts: dict[str, Counter[str]] = {
            "Fire": Counter(),
            "No Fire": Counter(),
        }
        self.image_iou_sum = 0.0
        self.image_dice_sum = 0.0
        self.image_score_count = 0
        self.fire_iou_sum = 0.0
        self.fire_dice_sum = 0.0
        self.fire_score_count = 0

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        labels: list[str] | tuple[str, ...],
    ) -> None:
        predictions = predictions.bool().flatten(start_dim=1)
        targets = targets.bool().flatten(start_dim=1)

        tp_values = (predictions & targets).sum(dim=1).cpu().tolist()
        fp_values = (predictions & ~targets).sum(dim=1).cpu().tolist()
        fn_values = (~predictions & targets).sum(dim=1).cpu().tolist()
        tn_values = (~predictions & ~targets).sum(dim=1).cpu().tolist()

        for label, tp, fp, fn, tn in zip(
            labels,
            tp_values,
            fp_values,
            fn_values,
            tn_values,
        ):
            if label not in self.label_counts:
                raise ValueError(f"Unexpected dataset label: {label!r}")

            self.tp += tp
            self.fp += fp
            self.fn += fn
            self.tn += tn

            gt_pixels = tp + fn
            predicted_pixels = tp + fp
            union = tp + fp + fn
            dice_denominator = 2 * tp + fp + fn

            self.sample_counts["samples"] += 1
            if gt_pixels == 0:
                self.sample_counts["empty_ground_truth"] += 1
                self.label_counts[label]["empty_ground_truth"] += 1
            if predicted_pixels == 0:
                self.sample_counts["empty_prediction"] += 1
                self.label_counts[label]["empty_prediction"] += 1
            if gt_pixels == 0 and predicted_pixels == 0:
                self.sample_counts["both_empty"] += 1
                self.label_counts[label]["both_empty"] += 1

            if union > 0:
                image_iou = tp / union
                image_dice = 2 * tp / dice_denominator
                self.image_iou_sum += image_iou
                self.image_dice_sum += image_dice
                self.image_score_count += 1

                if label == "Fire":
                    self.fire_iou_sum += image_iou
                    self.fire_dice_sum += image_dice
                    self.fire_score_count += 1

            if label == "No Fire":
                self.no_fire_tp += tp
                self.no_fire_fp += fp
                self.no_fire_fn += fn
                self.no_fire_tn += tn
                self.sample_counts["no_fire_samples"] += 1
                if predicted_pixels > 0:
                    self.sample_counts["no_fire_images_with_false_positive"] += 1
            else:
                self.sample_counts["fire_samples"] += 1

    def summary(self) -> dict[str, Any]:
        return {
            "fire_only": {
                "iou": safe_divide(self.fire_iou_sum, self.fire_score_count),
                "dice": safe_divide(self.fire_dice_sum, self.fire_score_count),
                "scored_images": self.fire_score_count,
            },
            "no_fire": {
                "image_false_positive_rate": safe_divide(
                    self.sample_counts["no_fire_images_with_false_positive"],
                    self.sample_counts["no_fire_samples"],
                ),
                "images_with_false_positive": self.sample_counts[
                    "no_fire_images_with_false_positive"
                ],
                "images": self.sample_counts["no_fire_samples"],
                "pixel_false_positive_rate": safe_divide(
                    self.no_fire_fp,
                    self.no_fire_fp + self.no_fire_tn,
                ),
            },
            "global_pixel": {
                "iou": safe_divide(self.tp, self.tp + self.fp + self.fn),
                "dice": safe_divide(
                    2 * self.tp,
                    2 * self.tp + self.fp + self.fn,
                ),
                "precision": safe_divide(self.tp, self.tp + self.fp),
                "recall": safe_divide(self.tp, self.tp + self.fn),
                "confusion_counts": {
                    "tp": self.tp,
                    "fp": self.fp,
                    "fn": self.fn,
                    "tn": self.tn,
                },
            },
            "per_image_average": {
                "iou": safe_divide(self.image_iou_sum, self.image_score_count),
                "dice": safe_divide(self.image_dice_sum, self.image_score_count),
                "scored_images_excluding_both_empty": self.image_score_count,
            },
            "counts": {
                "samples": self.sample_counts["samples"],
                "fire_samples": self.sample_counts["fire_samples"],
                "no_fire_samples": self.sample_counts["no_fire_samples"],
                "empty_ground_truth": self.sample_counts["empty_ground_truth"],
                "empty_prediction": self.sample_counts["empty_prediction"],
                "both_empty": self.sample_counts["both_empty"],
                "empty_ground_truth_by_label": {
                    label: self.label_counts[label]["empty_ground_truth"]
                    for label in ("Fire", "No Fire")
                },
                "empty_prediction_by_label": {
                    label: self.label_counts[label]["empty_prediction"]
                    for label in ("Fire", "No Fire")
                },
                "both_empty_by_label": {
                    label: self.label_counts[label]["both_empty"]
                    for label in ("Fire", "No Fire")
                },
            },
        }


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, Any]:
    model = get_pred_model("pidnet_s", 1)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"]

    # Inference omits the training-only auxiliary segmentation and boundary heads.
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(
            "Checkpoint is missing inference model parameters: "
            f"{incompatible.missing_keys}"
        )
    unexpected = [
        key
        for key in incompatible.unexpected_keys
        if not key.startswith(("seghead_p.", "seghead_d."))
    ]
    if unexpected:
        raise RuntimeError(
            f"Checkpoint has unexpected non-auxiliary parameters: {unexpected}"
        )

    model.to(device)
    model.eval()
    return model, checkpoint.get("epoch")


def evaluate_thresholds(
    model: torch.nn.Module,
    loader: DataLoader,
    thresholds: list[float],
    device: torch.device,
) -> dict[float, dict[str, Any]]:
    accumulators = {
        threshold: MetricAccumulator()
        for threshold in thresholds
    }

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["mask"].to(device).ge(0.5)
            logits = model(images)

            if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
                raise RuntimeError(
                    "Inference model must return a BCHW logits tensor"
                )
            if logits.shape[1] != 1:
                raise RuntimeError(
                    f"Expected one binary logit channel, got {logits.shape[1]}"
                )
            if logits.shape[-2:] != targets.shape[-2:]:
                logits = F.interpolate(
                    logits,
                    size=targets.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            probabilities = torch.sigmoid(logits)
            for threshold, accumulator in accumulators.items():
                predictions = probabilities.ge(threshold)
                accumulator.update(
                    predictions,
                    targets,
                    batch["label"],
                )

    return {
        threshold: accumulator.summary()
        for threshold, accumulator in accumulators.items()
    }


def select_threshold(
    metrics: dict[float, dict[str, Any]],
    selection_metric: str,
) -> float:
    score_key = "iou" if selection_metric == "fire_iou" else "dice"
    eligible = [
        threshold
        for threshold, result in metrics.items()
        if result["fire_only"][score_key] is not None
    ]
    if not eligible:
        raise RuntimeError(
            "Cannot select a threshold: validation data has no scored Fire images"
        )

    return max(
        eligible,
        key=lambda threshold: (
            metrics[threshold]["fire_only"][score_key],
            -abs(threshold - 0.5),
            threshold,
        ),
    )


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )

    dataset = FLAME3SegmentationDataset(
        manifest_path=str(args.manifest),
        pseudolabel_dir=str(args.pseudolabel_dir),
        split=args.split,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model, checkpoint_epoch = load_model(args.checkpoint, device)
    metrics = evaluate_thresholds(model, loader, args.thresholds, device)
    selected_threshold = select_threshold(metrics, args.selection_metric)

    report = {
        "evaluation": "validation_threshold_selection",
        "manifest": str(args.manifest.resolve()),
        "split": args.split,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": checkpoint_epoch,
        "pseudolabel_dir": str(args.pseudolabel_dir.resolve()),
        "device": str(device),
        "batch_size": args.batch_size,
        "shuffle": False,
        "candidate_thresholds": args.thresholds,
        "selection_metric": args.selection_metric,
        "selected_threshold": selected_threshold,
        "selected_validation_score": metrics[selected_threshold]["fire_only"][
            "iou" if args.selection_metric == "fire_iou" else "dice"
        ],
        "metrics_by_threshold": {
            f"{threshold:.6g}": result
            for threshold, result in metrics.items()
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"\nSaved validation report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
