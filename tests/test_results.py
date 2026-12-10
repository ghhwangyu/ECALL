import csv
import unittest
from decimal import Decimal
from pathlib import Path, PurePosixPath


RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_results(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PublishedResultsTests(unittest.TestCase):
    def test_all_cases_and_archive_precision(self):
        for filename, expected_count in (("kernel_metrics.csv", 48), ("reconstruction_metrics.csv", 60)):
            rows = read_results(filename)
            conditions = {(row["dataset"], row["method"], row["blur"], row["condition"]) for row in rows}
            self.assertEqual(len(rows), expected_count)
            self.assertEqual(len(conditions), expected_count)
            for row in rows:
                self.assertEqual(Decimal(row["archive_sigma_px"]), 4 * Decimal(row["paper_sigma_px"]))
                if filename == "reconstruction_metrics.csv":
                    for key, tolerance in (("ssim", "0.0001"), ("psnr_db", "0.01")):
                        archived = Decimal(row[f"{key}_archived"])
                        published = Decimal(row[f"{key}_reported"])
                        self.assertLess(abs(archived - published), Decimal(tolerance))
                    self.assertFalse(PurePosixPath(row["source"]).is_absolute())

    def test_figure_manifest(self):
        rows = read_results("figure_manifest.csv")
        self.assertEqual([row["figure"] for row in rows], ["6", "7", "8", "9"])
        for row in rows:
            self.assertEqual(len(bytes.fromhex(row["sha256"])), 32)
            self.assertFalse(PurePosixPath(row["saved_asset"]).is_absolute())
