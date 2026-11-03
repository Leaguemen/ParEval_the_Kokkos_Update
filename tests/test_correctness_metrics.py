"""Checks for sample-level correctness metrics used by the thesis notebook."""

import unittest

import pandas as pd

from analysis.correctness import pass_at_k, summarize_correctness_metrics


class CorrectnessMetricTests(unittest.TestCase):
    def test_pass_at_k_extremes_and_mixed_samples(self):
        self.assertEqual(pass_at_k(5, 0, 5), 0.0)
        self.assertEqual(pass_at_k(5, 5, 1), 1.0)
        self.assertAlmostEqual(pass_at_k(5, 2, 1), 0.4)
        self.assertAlmostEqual(pass_at_k(5, 2, 2), 0.7)
        self.assertEqual(pass_at_k(5, 2, 5), 1.0)

    def test_failed_builds_stay_in_denominator(self):
        frame = pd.DataFrame([
            {"name": "a", "problem_type": "test", "did_build": True, "success": True},
            {"name": "a", "problem_type": "test", "did_build": True, "success": False},
            {"name": "a", "problem_type": "test", "did_build": False, "success": False},
            {"name": "a", "problem_type": "test", "did_build": False, "success": False},
            {"name": "a", "problem_type": "test", "did_build": False, "success": False},
        ])
        problems, files = summarize_correctness_metrics({"test.json": frame})
        self.assertEqual(int(files.loc[0, "samples"]), 5)
        self.assertEqual(int(files.loc[0, "compiled"]), 2)
        self.assertEqual(int(files.loc[0, "successful"]), 1)
        self.assertAlmostEqual(files.loc[0, "compilation_rate"], 0.4)
        self.assertAlmostEqual(files.loc[0, "success_rate"], 0.2)
        self.assertAlmostEqual(files.loc[0, "pass@1"], 0.2)
        self.assertEqual(problems.loc[0, "pass@5"], 1.0)

    def test_insufficient_samples_rejected(self):
        frame = pd.DataFrame([
            {"name": "a", "problem_type": "test", "did_build": True, "success": True},
        ])
        with self.assertRaisesRegex(ValueError, "only 1 samples"):
            summarize_correctness_metrics({"test.json": frame})


if __name__ == "__main__":
    unittest.main()
