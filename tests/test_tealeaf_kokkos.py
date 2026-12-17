"""Exercise the ParEval integration without generating or compiling model code."""
import json
from pathlib import Path
from subprocess import CompletedProcess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drivers"))
from cpp.tealeaf_driver import TeaLeafDriver, tea
from driver_wrapper import RunOutput


def read_json(path):
    return json.loads((ROOT / path).read_text())


class TeaLeafTests(unittest.TestCase):
    def setUp(self):
        self.prompt, = read_json("prompts/tealeaf-kokkos-prompts.json")
        self.driver = TeaLeafDriver(
            parallelism_model="kokkos",
            launch_configs=read_json("configs/launch_configs/tealeaf.json"),
            problem_sizes=read_json("configs/problem_sizes/problem_sizes.json"),
        )

    def test_prompt_and_driver_match(self):
        p = self.prompt
        self.assertEqual(p["parallelism_model"], "kokkos")
        self.assertNotIn("outputs", p)
        self.assertIn(p, read_json("prompts/kokkos-prompts.json"))
        path = Path(p["problem_type"], p["name"])
        raw = (ROOT / "prompts/raw" / path / "kokkos").read_text()
        self.assertEqual(p["prompt"], "#include <Kokkos_Core.hpp>\n\n" + raw.rstrip())
        self.assertTrue(p["prompt"].endswith(
            "void cg_calc_p(int x, int y, int halo_depth, double beta, KView &p, KView &r) {"))
        self.assertTrue((ROOT / "drivers/cpp/benchmarks" / path / "kokkos.cc").is_file())

    def test_dry_run_does_not_score_a_pass(self):
        self.driver.dry = True
        self.prompt["outputs"] = ["#error dry run"]
        result, = self.driver.test_all_outputs_in_prompt(self.prompt)["outputs"]
        self.assertFalse(result["are_all_valid"])
        self.assertIsNone(result["runs"][0]["is_valid"])

    def test_both_checks_are_required(self):
        demo = (tea.HERE / "example.cpp").read_text()
        self.prompt["outputs"] = [demo] * 4
        control = {"Expected": 100.0, "Actual": 100.0}
        proc = CompletedProcess([], 0, "", "")

        def setup(benchmark, size):
            self.driver.source = self.driver.work / "generated-code.hpp"
            self.driver.controls = [control]
            self.driver.compile_cmd = []

        def kernel(ok):
            status = "PASS" if ok else "FAIL"
            metrics = "OriginalKokkos: 0.004\nTime: 0.002\nBestSequential: 0.015\n" if ok else ""
            return RunOutput(0, f"Kernel: {status}\n{metrics}Validation: {status}\n", "", {"num_threads": 4})

        with patch.object(self.driver, "_setup", side_effect=setup) as prepare, \
             patch.object(self.driver, "_command", return_value=proc), \
             patch.object(self.driver, "run", side_effect=[kernel(False)] + [kernel(True) for _ in range(3)]), \
             patch.object(self.driver, "_application", side_effect=[
                 (proc, True, control), (proc, False, control),
                 (proc, True, dict(control, Actual=100.002)),
                 (proc, True, dict(control, Actual=100.0001))]):
            results = self.driver.test_all_outputs_in_prompt(self.prompt)["outputs"]
        prepare.assert_called_once()
        self.assertEqual([r["are_all_valid"] for r in results], [False, False, False, True])
        self.assertEqual([r["runs"][0]["application_passed"] for r in results],
                         [True, False, False, True])
        self.assertIsNone(results[0]["runs"][0]["original_kokkos_runtime"])
        self.assertEqual(results[-1]["runs"][0]["original_kokkos_runtime"], 0.004)
        self.assertEqual(results[-1]["runs"][0]["runtime"], 0.002)
        self.assertEqual(results[-1]["best_sequential_runtime"], 0.015)

    def test_invalid_control_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tea.out"
            report = ("Backend space: OpenMP\nExpected 12\nActual 12\n"
                      "check_result = 1\nProblem: 10x10@10\nOutcome: PASSED\n")
            path.write_text(report.replace("Actual 12", "Actual nan"))
            self.assertFalse(tea.read_report(path, "openmp", True)[0])
            path.write_text(report.replace("check_result = 1", "check_result = 0"))
            self.assertFalse(tea.read_report(path, "openmp", True)[0])
            path.write_text(report)
            self.assertFalse(tea.read_report(path, "serial", True)[0])
            self.assertTrue(tea.read_report(path, "openmp", True)[0])


if __name__ == "__main__":
    unittest.main()
