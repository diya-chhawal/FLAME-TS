import unittest
from collections import Counter

from scripts.initialize_pseudolabel_manual_review import (
    PRELIMINARY_OBSERVATIONS,
    apply_preliminary_observations,
    build_initial_review_rows,
    build_summary,
)


OVERLAP_IDS = (
    "00074",
    "00106",
    "00175",
    "00233",
    "00255",
    "00279",
    "00294",
    "00364",
    "00370",
    "00387",
    "00395",
    "00493",
    "00510",
    "00548",
    "00570",
)


def overlap_source_row(sample_id, split="train"):
    return {
        "sample_id": sample_id,
        "split": split,
        "flag_category": "overlap_both_flags",
        "sam_area_percent": "0.05",
        "thermal_candidate_percent": "0.8",
        "sam_to_thermal_area_ratio": "0.0625",
        "ratio_under_10pct": "True",
        "sam_area_under_0_1pct": "True",
    }


class ManualReviewInitializationTests(unittest.TestCase):
    def test_all_15_overlap_ids_appear_once_with_no_test_samples(self):
        source_rows = [
            overlap_source_row(sample_id, "validation" if sample_id == "00175" else "train")
            for sample_id in OVERLAP_IDS
        ]
        source_rows.append(
            {
                **overlap_source_row("00999", "test"),
                "flag_category": "ratio_only",
            }
        )

        annotations = build_initial_review_rows(source_rows)
        updated = apply_preliminary_observations(annotations, annotations)

        counts = Counter(row["sample_id"] for row in updated)
        self.assertEqual(len(updated), 15)
        self.assertEqual(set(counts), set(OVERLAP_IDS))
        self.assertTrue(all(count == 1 for count in counts.values()))
        self.assertTrue(all(row["split"] in {"train", "validation"} for row in updated))
        self.assertEqual(
            {row["sample_id"]: row["split"] for row in updated},
            {row["sample_id"]: row["split"] for row in annotations},
        )
        self.assertTrue(all(row["review_category"] == "UNREVIEWED" for row in updated))
        self.assertTrue(all(row["reviewer_notes"] == "" for row in updated))
        self.assertTrue(all(row["correction_required"] == "" for row in updated))
        self.assertEqual(
            {row["sample_id"]: row["preliminary_observation"] for row in updated},
            PRELIMINARY_OBSERVATIONS,
        )
        for before, after in zip(annotations, updated):
            for field in (
                "sample_id",
                "split",
                "sam_area_percent",
                "thermal_area_percent",
                "retention_percent",
                "review_category",
                "reviewer_notes",
                "correction_required",
            ):
                self.assertEqual(after[field], before[field])

    def test_rejects_test_sample_if_it_is_in_the_overlap_group(self):
        source_rows = [
            overlap_source_row(sample_id, "validation" if sample_id == "00175" else "train")
            for sample_id in OVERLAP_IDS[:-1]
        ]
        source_rows.append(overlap_source_row("00570", "test"))

        with self.assertRaisesRegex(ValueError, "Unsupported split"):
            build_initial_review_rows(source_rows)

    def test_initial_summary_counts_unreviewed_and_decision_categories(self):
        annotations = build_initial_review_rows(
            [
                overlap_source_row(sample_id, "validation" if sample_id == "00175" else "train")
                for sample_id in OVERLAP_IDS
            ]
        )

        summary = build_summary(annotations)

        self.assertEqual(summary["review_category_counts"]["UNREVIEWED"], 15)
        self.assertEqual(summary["reviewed_count"], 0)
        self.assertEqual(summary["preliminary_observation_count"], 0)
        for category in (
            "GOOD_MASK",
            "UNDER_SEGMENTED",
            "FALSE_POSITIVE",
            "UNCERTAIN",
            "SMOKE_DOMINATED",
        ):
            self.assertEqual(summary["review_category_counts"][category], 0)
        self.assertEqual(summary["by_split"]["train"]["sample_count"], 14)
        self.assertEqual(summary["by_split"]["validation"]["sample_count"], 1)

    def test_preliminary_observations_do_not_count_as_final_decisions(self):
        annotations = build_initial_review_rows(
            [
                overlap_source_row(sample_id, "validation" if sample_id == "00175" else "train")
                for sample_id in OVERLAP_IDS
            ]
        )
        annotated = apply_preliminary_observations(annotations, annotations)

        summary = build_summary(annotated)

        self.assertEqual(summary["preliminary_observation_count"], 15)
        self.assertEqual(summary["reviewed_count"], 0)
        self.assertEqual(summary["review_category_counts"]["UNREVIEWED"], 15)


if __name__ == "__main__":
    unittest.main()
