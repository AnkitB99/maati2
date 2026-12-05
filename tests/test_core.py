"""Unit tests - run with:  python -m unittest discover -s tests -v   (from project root)"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soil_core as sc
from predictor import load_model, predict


class TestValidation(unittest.TestCase):
    def test_valid_record(self):
        clean, errors, warnings = sc.validate_input(sc.SAMPLE_RECORDS["Healthy loam"])
        self.assertEqual(errors, [])
        self.assertEqual(set(clean), set(sc.FEATURES))

    def test_missing_value(self):
        rec = dict(sc.SAMPLE_RECORDS["Healthy loam"]); rec.pop("K")
        _, errors, _ = sc.validate_input(rec)
        self.assertEqual(len(errors), 1)

    def test_blank_and_non_numeric(self):
        rec = dict(sc.SAMPLE_RECORDS["Healthy loam"]); rec["pH"] = ""; rec["N"] = "abc"
        _, errors, _ = sc.validate_input(rec)
        self.assertEqual(len(errors), 2)

    def test_out_of_range(self):
        rec = dict(sc.SAMPLE_RECORDS["Healthy loam"]); rec["pH"] = 14; rec["moisture"] = -5
        _, errors, _ = sc.validate_input(rec)
        self.assertEqual(len(errors), 2)

    def test_nan_inf(self):
        rec = dict(sc.SAMPLE_RECORDS["Healthy loam"]); rec["P"] = float("nan"); rec["K"] = float("inf")
        _, errors, _ = sc.validate_input(rec)
        self.assertEqual(len(errors), 2)

    def test_warning_for_extreme_ph(self):
        rec = dict(sc.SAMPLE_RECORDS["Healthy loam"]); rec["pH"] = 3.5
        _, errors, warnings = sc.validate_input(rec)
        self.assertEqual(errors, [])
        self.assertTrue(warnings)


class TestRules(unittest.TestCase):
    def test_score_bounds(self):
        for rec in sc.SAMPLE_RECORDS.values():
            self.assertTrue(0.0 <= sc.rule_score(rec) <= 1.0)

    def test_rule_categories_of_samples(self):
        self.assertEqual(sc.score_to_class(sc.rule_score(sc.SAMPLE_RECORDS["Healthy loam"])), "Good")
        self.assertEqual(sc.score_to_class(sc.rule_score(sc.SAMPLE_RECORDS["Acidic, nutrient-poor"])), "Poor")

    def test_status_labels(self):
        st = sc.parameter_status({"pH": 6.8, "moisture": 30, "N": 100, "P": 15, "K": 400})
        self.assertEqual(st["pH"][0], "Optimal")
        self.assertEqual(st["N"][0], "Low")
        self.assertEqual(st["P"][0], "Medium")
        self.assertEqual(st["K"][0], "High")

    def test_recommendations_and_report(self):
        rec = sc.SAMPLE_RECORDS["Acidic, nutrient-poor"]
        tips = sc.recommendations(rec, "Poor")
        self.assertTrue(any("acidic" in t for t in tips))
        rep = sc.build_report(rec, "Poor", {"Poor": 0.9, "Moderate": 0.1, "Good": 0.0})
        self.assertIn("POOR", rep)
        self.assertIn("NOT a substitute", rep)

    def test_crop_suggestions(self):
        cs = sc.crop_suggestions({"pH": 6.5})
        self.assertIn("Wheat", cs["suitable"])


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_model()

    def test_probabilities_sum_to_one(self):
        cat, probs = predict(self.bundle, sc.SAMPLE_RECORDS["Healthy loam"])
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertIn(cat, sc.CLASSES)

    def test_clear_cases(self):
        self.assertEqual(predict(self.bundle, sc.SAMPLE_RECORDS["Healthy loam"])[0], "Good")
        self.assertEqual(predict(self.bundle, sc.SAMPLE_RECORDS["Acidic, nutrient-poor"])[0], "Poor")

    def test_monotonic_sanity(self):
        good = {"pH": 6.8, "moisture": 30, "N": 450, "P": 22, "K": 240}
        bad = dict(good, N=120, P=4, K=50)
        self.assertGreater(predict(self.bundle, good)[1]["Good"], predict(self.bundle, bad)[1]["Good"])


if __name__ == "__main__":
    unittest.main()
