"""Definitions, matching, and exclusions for thesis portability metrics."""

import json
from pathlib import Path
import tempfile
import unittest

from analysis.performance_portability import (
    analyze_portability,
    backend_efficiency,
    harmonic_portability,
    portable_at_k,
    summarize_portability,
)


class PerformancePortabilityTests(unittest.TestCase):
    def test_uncapped_harmonic_mean_and_portable_at_k(self):
        self.assertEqual(backend_efficiency(8, 2), 4)
        self.assertAlmostEqual(
            harmonic_portability({"serial": 2, "openmp": 4, "cuda": 8}),
            24 / 7,
        )
        self.assertEqual(
            harmonic_portability({"serial": 2, "openmp": None, "cuda": 8}), 0
        )
        self.assertAlmostEqual(portable_at_k(5, 2, 2), 0.7)
        self.assertEqual(portable_at_k(5, 2, 5), 1.0)

    def test_dataset_analysis_excludes_unverified_and_unequal_workloads(self):
        def sample(runtime, *, threads=None, valid=True):
            return {
                "generated_output": "same Kokkos source",
                "did_build": True,
                "runs": [{
                    "num_threads": threads,
                    "runtime": runtime,
                    "did_run": True,
                    "is_valid": valid,
                    "exit_code": 0,
                }],
            }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {kind: {backend: root / f"{kind}-{backend}.json"
                            for backend in ("serial", "openmp", "cuda")}
                     for kind in ("kokkos", "native")}
            for kind, group in files.items():
                for backend, path in group.items():
                    threads = 32 if backend == "openmp" else None
                    if kind == "kokkos":
                        outputs = [sample(2, threads=threads),
                                   sample(2, threads=threads, valid=backend != "cuda")]
                    else:
                        outputs = [sample(2, threads=threads), sample(4, threads=threads),
                                   sample(100, threads=threads, valid=False)]
                    path.write_text(json.dumps([
                        {"name": name, "problem_type": "test",
                         "outputs": outputs}
                        for name in ("included", "unequal", "unverified")
                    ]))
            sizes = {path.name: {"included": "(1<<10)", "unequal": 1024}
                     for group in files.values() for path in group.values()}
            sizes[files["native"]["cuda"].name]["unequal"] = 2048
            samples, problems, excluded = analyze_portability(
                files["kokkos"], files["native"], sizes, llm="GPT",
                openmp_threads=32, ks=(1, 2),
            )

        self.assertEqual(len(samples), 2)
        self.assertEqual(problems.loc[0, "portable_samples"], 1)
        self.assertAlmostEqual(problems.loc[0, "portable@1"], 0.5)
        self.assertEqual(problems.loc[0, "portable@2"], 1.0)
        # Native valid runtimes 2 and 4 have median 3; invalid 100 is omitted.
        self.assertEqual(samples.loc[0, "baseline_cuda"], 3)
        self.assertEqual(samples.loc[0, "phi"], 1.5)
        self.assertEqual(samples.loc[1, "phi"], 0)
        self.assertEqual(set(excluded["name"]), {"unequal", "unverified"})
        self.assertEqual(summarize_portability(problems).loc[0, "comparable_problems"], 1)


if __name__ == "__main__":
    unittest.main()
