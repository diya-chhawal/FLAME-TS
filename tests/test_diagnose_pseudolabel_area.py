import unittest

import numpy as np

from scripts.diagnose_pseudolabel_area import (
    calculate_sample_statistics,
    successful_fire_rows,
    summarize_rows,
)


class SampleSelectionTests(unittest.TestCase):
    def test_only_successful_fire_samples_from_train_and_validation_are_selected(self):
        metadata = [
            {"label": "Fire", "stem": "00001", "split": "train", "status": "success", "sam_run": "True"},
            {"label": "Fire", "stem": "00002", "split": "validation", "status": "success", "sam_run": "True"},
            {"label": "Fire", "stem": "00003", "split": "test", "status": "success", "sam_run": "True"},
            {"label": "No Fire", "stem": "00004", "split": "train", "status": "success", "sam_run": "True"},
            {"label": "Fire", "stem": "00005", "split": "train", "status": "failed", "sam_run": "False"},
        ]
        manifest = [
            {"label": row["label"], "stem": row["stem"], "split": row["split"]}
            for row in metadata
        ]

        selected = successful_fire_rows(metadata, manifest)

        self.assertEqual([row["stem"] for row in selected], ["00001", "00002"])


class MaskMeasurementTests(unittest.TestCase):
    def test_computes_areas_ratio_bbox_and_small_mask_flags(self):
        thermal = np.zeros((512, 640), dtype=bool)
        thermal[10:12, 20:25] = True
        sam = np.zeros_like(thermal)
        sam[10, 22] = True

        result = calculate_sample_statistics(
            "00282",
            "train",
            (640, 512),
            thermal,
            sam,
        )

        self.assertEqual(result["thermal_candidate_pixels"], 10)
        self.assertEqual(result["sam_pixels"], 1)
        self.assertAlmostEqual(result["sam_to_thermal_area_ratio"], 0.1)
        self.assertAlmostEqual(result["sam_area_percent"], 100 / (640 * 512))
        self.assertEqual(result["thermal_bbox_width_px"], 5)
        self.assertEqual(result["thermal_bbox_height_px"], 2)
        self.assertEqual(result["sam_bbox_width_px"], 1)
        self.assertEqual(result["sam_bbox_height_px"], 1)
        self.assertFalse(result["sam_retains_under_10pct"])
        self.assertTrue(result["sam_area_under_0_1pct"])
        self.assertFalse(result["thermal_empty"])
        self.assertFalse(result["sam_empty"])

    def test_flags_nonempty_thermal_candidate_with_empty_sam_mask(self):
        thermal = np.zeros((512, 640), dtype=bool)
        thermal[3, 5] = True
        sam = np.zeros_like(thermal)

        result = calculate_sample_statistics(
            "00282",
            "validation",
            (640, 512),
            thermal,
            sam,
        )

        self.assertEqual(result["sam_to_thermal_area_ratio"], 0.0)
        self.assertTrue(result["sam_retains_under_10pct"])
        self.assertTrue(result["sam_empty"])
        self.assertTrue(result["thermal_nonempty_sam_empty"])
        self.assertEqual(result["sam_bbox_width_px"], 0)
        self.assertEqual(result["sam_bbox_height_px"], 0)

    def test_rejects_mismatched_mask_dimensions(self):
        with self.assertRaisesRegex(ValueError, "Mask dimensions differ"):
            calculate_sample_statistics(
                "00282",
                "train",
                (640, 512),
                np.zeros((512, 640), dtype=bool),
                np.zeros((256, 320), dtype=bool),
            )

    def test_summary_includes_aggregate_area_ratio(self):
        rows = [
            {
                "sample_id": "00001",
                "split": "train",
                "image_width_px": 640,
                "image_height_px": 512,
                "thermal_candidate_pixels": 10,
                "sam_pixels": 2,
                "sam_to_thermal_area_ratio": 0.2,
                "thermal_empty": False,
                "sam_empty": False,
                "thermal_nonempty_sam_empty": False,
                "sam_retains_under_10pct": False,
                "sam_area_under_0_1pct": True,
                "sam_area_percent": 0.1,
                "thermal_candidate_area_percent": 0.5,
                "thermal_bbox_width_px": 4,
                "thermal_bbox_height_px": 3,
                "sam_bbox_width_px": 2,
                "sam_bbox_height_px": 1,
            },
            {
                "sample_id": "00002",
                "split": "train",
                "image_width_px": 640,
                "image_height_px": 512,
                "thermal_candidate_pixels": 30,
                "sam_pixels": 3,
                "sam_to_thermal_area_ratio": 0.1,
                "thermal_empty": False,
                "sam_empty": False,
                "thermal_nonempty_sam_empty": False,
                "sam_retains_under_10pct": False,
                "sam_area_under_0_1pct": True,
                "sam_area_percent": 0.2,
                "thermal_candidate_area_percent": 1.0,
                "thermal_bbox_width_px": 6,
                "thermal_bbox_height_px": 5,
                "sam_bbox_width_px": 3,
                "sam_bbox_height_px": 1,
            },
        ]

        summary = summarize_rows(rows)

        self.assertAlmostEqual(summary["aggregate_sam_to_thermal_area_ratio"], 5 / 40)


if __name__ == "__main__":
    unittest.main()
