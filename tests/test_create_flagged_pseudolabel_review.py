import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.create_flagged_pseudolabel_review import (
    ReviewSample,
    build_review_groups,
    create_contact_sheet_page,
)


def statistics_row(sample_id, split, ratio_flag, area_flag):
    return {
        "sample_id": sample_id,
        "split": split,
        "sam_area_percent": "0.05",
        "thermal_candidate_area_percent": "0.8",
        "sam_to_thermal_area_ratio": "0.06",
        "sam_retains_under_10pct": str(ratio_flag),
        "sam_area_under_0_1pct": str(area_flag),
    }


class FlagGroupingTests(unittest.TestCase):
    def test_splits_overlap_and_single_flag_categories(self):
        rows = [
            statistics_row("00001", "train", True, True),
            statistics_row("00002", "train", True, False),
            statistics_row("00003", "validation", False, True),
            statistics_row("00004", "validation", False, False),
        ]
        summary = {
            "flagged_samples": {
                "sam_retains_less_than_10_percent_of_thermal": [
                    {"sample_id": "00001", "split": "train"},
                    {"sample_id": "00002", "split": "train"},
                ],
                "sam_area_below_0_1_percent_of_image": [
                    {"sample_id": "00001", "split": "train"},
                    {"sample_id": "00003", "split": "validation"},
                ],
            }
        }

        groups = build_review_groups(rows, summary)

        self.assertEqual([row["sample_id"] for row in groups["overlap_both_flags"]], ["00001"])
        self.assertEqual([row["sample_id"] for row in groups["ratio_only"]], ["00002"])
        self.assertEqual([row["sample_id"] for row in groups["area_only"]], ["00003"])

    def test_rejects_mismatch_between_csv_flags_and_json_summary(self):
        rows = [statistics_row("00001", "train", True, False)]
        summary = {
            "flagged_samples": {
                "sam_retains_less_than_10_percent_of_thermal": [],
                "sam_area_below_0_1_percent_of_image": [],
            }
        }

        with self.assertRaisesRegex(ValueError, "Flag disagreement"):
            build_review_groups(rows, summary)


class NativeResolutionSheetTests(unittest.TestCase):
    def test_contact_sheet_pastes_panels_without_resizing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rgb_path = root / "rgb.png"
            candidate_path = root / "candidate.png"
            sam_path = root / "sam.png"
            Image.new("RGB", (40, 32), (20, 40, 60)).save(rgb_path)
            Image.new("L", (40, 32), 255).save(candidate_path)
            Image.new("L", (40, 32), 0).save(sam_path)
            sample = ReviewSample(
                sample_id="00001",
                split="train",
                sam_area_percent=0.05,
                thermal_candidate_percent=0.8,
                retention_ratio=0.06,
                flag_category="overlap_both_flags",
                rgb_path=rgb_path,
                thermal_candidate_path=candidate_path,
                sam_mask_path=sam_path,
            )
            output_path = root / "page.png"

            create_contact_sheet_page([sample], output_path, (40, 32))

            with Image.open(output_path) as page:
                self.assertEqual(page.size, (2 * 16 + 4 * 40 + 2 * 12 + 24, 2 * 16 + 36 + 2 * (24 + 32) + 12))


if __name__ == "__main__":
    unittest.main()
