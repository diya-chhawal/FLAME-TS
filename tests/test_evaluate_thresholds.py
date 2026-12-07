import unittest

import torch

from scripts.evaluate_thresholds import MetricAccumulator, select_threshold


class MetricAccumulatorTests(unittest.TestCase):
    def test_correct_empty_no_fire_sample_does_not_inflate_per_image_means(self):
        accumulator = MetricAccumulator()
        predictions = torch.tensor(
            [
                [[[1, 1, 0, 0]]],
                [[[0, 0, 0, 0]]],
            ],
            dtype=torch.bool,
        )
        targets = torch.tensor(
            [
                [[[1, 0, 0, 0]]],
                [[[0, 0, 0, 0]]],
            ],
            dtype=torch.bool,
        )

        accumulator.update(predictions, targets, ["Fire", "No Fire"])
        summary = accumulator.summary()

        self.assertAlmostEqual(summary["fire_only"]["iou"], 0.5)
        self.assertAlmostEqual(summary["fire_only"]["dice"], 2 / 3)
        self.assertAlmostEqual(summary["per_image_average"]["iou"], 0.5)
        self.assertAlmostEqual(summary["per_image_average"]["dice"], 2 / 3)
        self.assertEqual(
            summary["per_image_average"]["scored_images_excluding_both_empty"],
            1,
        )
        self.assertEqual(summary["no_fire"]["image_false_positive_rate"], 0.0)
        self.assertEqual(summary["counts"]["both_empty"], 1)
        self.assertEqual(summary["counts"]["empty_ground_truth"], 1)
        self.assertEqual(summary["counts"]["empty_prediction"], 1)
        self.assertEqual(
            summary["global_pixel"]["confusion_counts"],
            {"tp": 1, "fp": 1, "fn": 0, "tn": 6},
        )

    def test_no_fire_false_positive_affects_pixel_metrics_and_false_positive_rates(self):
        accumulator = MetricAccumulator()
        predictions = torch.tensor(
            [
                [[[1, 1, 0, 0]]],
                [[[0, 1, 0, 0]]],
            ],
            dtype=torch.bool,
        )
        targets = torch.tensor(
            [
                [[[1, 0, 0, 0]]],
                [[[0, 0, 0, 0]]],
            ],
            dtype=torch.bool,
        )

        accumulator.update(predictions, targets, ["Fire", "No Fire"])
        summary = accumulator.summary()

        self.assertEqual(summary["no_fire"]["image_false_positive_rate"], 1.0)
        self.assertEqual(summary["no_fire"]["pixel_false_positive_rate"], 0.25)
        self.assertAlmostEqual(summary["global_pixel"]["precision"], 1 / 3)
        self.assertEqual(summary["global_pixel"]["recall"], 1.0)
        self.assertAlmostEqual(summary["global_pixel"]["iou"], 1 / 3)
        self.assertAlmostEqual(summary["global_pixel"]["dice"], 0.5)
        self.assertAlmostEqual(summary["per_image_average"]["iou"], 0.25)
        self.assertAlmostEqual(summary["per_image_average"]["dice"], 1 / 3)

    def test_threshold_selection_uses_fire_metric_and_deterministic_tie_break(self):
        metrics = {
            0.2: {"fire_only": {"dice": 0.8, "iou": 0.6}},
            0.5: {"fire_only": {"dice": 0.8, "iou": 0.7}},
            0.8: {"fire_only": {"dice": 0.7, "iou": 0.5}},
        }

        self.assertEqual(select_threshold(metrics, "fire_dice"), 0.5)
        self.assertEqual(select_threshold(metrics, "fire_iou"), 0.5)


if __name__ == "__main__":
    unittest.main()
