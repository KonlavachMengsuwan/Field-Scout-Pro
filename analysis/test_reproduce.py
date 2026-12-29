"""Regression checks for the two paired field comparisons."""
import json
import unittest

from reproduce import DATA, calculate, check_row, mean_error, read_table


class FieldChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_table("paired_counts.csv")
        cls.bands = read_table("weed_bands.csv")
        cls.results = calculate(cls.rows, cls.bands)

    def test_saved_metrics(self):
        saved = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(self.results, saved)

    def test_size_boundaries(self):
        bands = self.results["detail"]["combined"]["weed"]["by_long_edge_px"]
        self.assertIsNone(bands["under_10"]["recall"])
        self.assertEqual(bands["under_30"]["recall"], 261 / 432)
        self.assertEqual(bands["under_30"]["precision"], 295 / 730)
        self.assertEqual(bands["under_30"]["within_band_matches"], 232)

    def test_paired_tiny_changes(self):
        changes = self.results["paired"]["combined"]["under_30"]
        self.assertEqual(changes, {"added": 70, "lost": 9, "retained": 191, "net": 61})
        invalid = dict(self.rows[0], tiny_lost=self.rows[0]["multi_tiny_hit"] + 1)
        with self.assertRaises(ValueError):
            check_row(invalid)

    def test_complete_pairs_and_count_error(self):
        for ed, pairs, mae in (("multi", 0, 3.5), ("detail", 1, 1.5)):
            crowded = self.results[ed]["potato_overlap10"]["potato"]
            self.assertEqual(crowded["overlapping"]["10"]["pairs_located"], pairs)
            self.assertEqual(crowded["mae"], mae)

    def test_mae_prevents_cancellation_across_photos(self):
        rows = [{"crop_ref": 1, "detail_crop_pred": count} for count in (0, 2)]
        self.assertEqual(mean_error(rows, "detail", "crop"), 1)

    def test_tampered_band(self):
        altered = [dict(r) for r in self.bands]
        altered[0]["reference"] += 1
        with self.assertRaises(ValueError):
            calculate(self.rows, altered)


if __name__ == "__main__":
    unittest.main()
