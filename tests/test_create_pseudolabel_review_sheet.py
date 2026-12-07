import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.create_pseudolabel_review_sheet import (
    TILE_SIZE,
    create_contact_sheet,
    select_samples,
    write_sample_csv,
)


def metadata_row(sample_id, split, area, label="Fire", status="success", sam_run="True"):
    return {
        "label": label,
        "stem": sample_id,
        "split": split,
        "status": status,
        "sam_run": sam_run,
        "sam_mask_area_percent": str(area),
        "thermal_candidate_percent": "0.63",
        "sam_predicted_iou": "0.88",
        "rgb_source": "",
        "mask_path": "",
    }


class SampleSelectionTests(unittest.TestCase):
    def test_selects_nearest_samples_but_never_test_split(self):
        metadata = [
            metadata_row("00282", "train", 0.15),
            metadata_row("00110", "validation", 0.151),
            metadata_row("00300", "train", 0.18),
            metadata_row("00999", "test", 0.150001),
            metadata_row("00400", "train", 0.149, label="No Fire"),
        ]
        manifest = [
            {"label": row["label"], "stem": row["stem"], "split": row["split"]}
            for row in metadata
        ]

        selected = select_samples(
            metadata,
            manifest,
            reference_sample="00282",
            count=3,
            splits=("train", "validation"),
        )

        self.assertEqual([row["sample_id"] for row in selected], ["00282", "00110", "00300"])
        self.assertTrue(all(row["split"] != "test" for row in selected))
        self.assertNotIn("00999", [row["sample_id"] for row in selected])

    def test_area_range_filters_candidates_without_changing_reference(self):
        metadata = [
            metadata_row("00282", "train", 0.15),
            metadata_row("00300", "train", 0.18),
            metadata_row("00301", "validation", 0.21),
        ]
        manifest = [
            {"label": row["label"], "stem": row["stem"], "split": row["split"]}
            for row in metadata
        ]

        selected = select_samples(
            metadata,
            manifest,
            reference_sample="00282",
            count=5,
            splits=("train", "validation"),
            min_percent=0.17,
            max_percent=0.20,
        )

        self.assertEqual([row["sample_id"] for row in selected], ["00300"])


class ContactSheetTests(unittest.TestCase):
    def test_writes_consistent_four_panel_rows_and_metrics_csv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            samples = []
            for sample_id in ("00282", "00110"):
                sample_dir = root / sample_id
                sample_dir.mkdir()
                rgb_path = sample_dir / "rgb.png"
                mask_path = sample_dir / f"fire_{sample_id}.png"
                candidate_path = sample_dir / f"fire_{sample_id}_thermal_candidate.png"
                Image.new("RGB", (640, 512), (20, 40, 60)).save(rgb_path)
                Image.new("L", (640, 512), 0).save(mask_path)
                Image.new("L", (640, 512), 255).save(candidate_path)
                samples.append(
                    {
                        "sample_id": sample_id,
                        "split": "train",
                        "foreground_percent": 0.15,
                        "thermal_candidate_percent": 0.63,
                        "sam_predicted_iou": 0.88,
                        "rgb_source": str(rgb_path),
                        "mask_path": str(mask_path),
                    }
                )

            sheet_path = root / "contact_sheet.png"
            csv_path = root / "samples.csv"
            create_contact_sheet(samples, sheet_path)
            write_sample_csv(samples, csv_path)

            expected_width = 2 * 14 + 4 * TILE_SIZE[0] + 3 * 12
            expected_row_height = 28 + 22 + TILE_SIZE[1] + 14
            with Image.open(sheet_path) as sheet:
                self.assertEqual(sheet.size, (expected_width, 2 * 14 + 2 * expected_row_height))
            with csv_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["sample_id"] for row in rows], ["00282", "00110"])
            self.assertEqual(rows[0]["split"], "train")
            self.assertEqual(rows[0]["foreground_percent"], "0.15")
            self.assertEqual(rows[0]["thermal_candidate_percent"], "0.63")
            self.assertEqual(rows[0]["sam_predicted_iou"], "0.88")


if __name__ == "__main__":
    unittest.main()
