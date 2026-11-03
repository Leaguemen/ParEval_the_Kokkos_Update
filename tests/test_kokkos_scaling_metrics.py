"""Strong-scaling definitions and sample eligibility for Kokkos OpenMP."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd


MODULE_PATH = Path(__file__).resolve().parents[1] / "analysis" / "metrics-scaling.py"
SPEC = importlib.util.spec_from_file_location("metrics_scaling", MODULE_PATH)
SCALING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCALING)


class KokkosScalingMetricTests(unittest.TestCase):
    def test_paired_speedup_and_maxima(self):
        times = {1: 12.0, 2: 7.0, 4: 4.0, 8: 3.0}
        self.assertEqual(SCALING.speedup_n_at_1(times, 4), 3.0)
        self.assertEqual(SCALING.efficiency_n_at_1(times, 4), 0.75)
        self.assertEqual(SCALING.speedup_max_at_1(times), 4.0)
        self.assertAlmostEqual(SCALING.efficiency_max_at_1(times), 12 / 14)
        with self.assertRaises(ValueError):
            SCALING.speedup_n_at_1(times, 16)

    def test_complete_valid_sweeps_only_and_problem_macro_average(self):
        counts = (1, 2, 4)

        def output(times, *, valid=True):
            return {
                "did_build": True,
                "runs": [
                    {"num_threads": n, "did_run": True, "is_valid": valid,
                     "exit_code": 0, "runtime": runtime}
                    for n, runtime in zip(counts, times)
                ],
            }

        tasks = [
            {"name": "a", "problem_type": "test", "parallelism_model": "kokkos",
             "outputs": [output((8, 4, 2)), output((8, 8, 8)), output((8, 4, 2), valid=False)]},
            {"name": "b", "problem_type": "test", "parallelism_model": "kokkos",
             "outputs": [output((8, 4, 2))]},
            {"name": "c", "problem_type": "test", "parallelism_model": "kokkos",
             "outputs": [{"did_build": False, "runs": None}]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps(tasks))
            samples, coverage = SCALING.load_kokkos_openmp_scaling(path, "GPT", counts)

        self.assertEqual(len(samples), 3)
        self.assertEqual(coverage.set_index("name").loc["c", "eligible_samples"], 0)
        task, model = SCALING.summarize_kokkos_openmp_scaling(samples, coverage, counts)
        self.assertEqual(model.loc[0, "eligible_tasks"], 2)
        self.assertEqual(model.loc[0, "eligible_samples"], 3)
        # Problem a averages speedups 4 and 1; b is 4. The macro mean is 3.25.
        self.assertAlmostEqual(model.loc[0, "speedup_4@1"], 3.25)
        self.assertAlmostEqual(model.loc[0, "efficiency_4@1"], 3.25 / 4)
        self.assertNotIn("c", task["name"].tolist())


if __name__ == "__main__":
    unittest.main()
