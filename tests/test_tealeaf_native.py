"""Native TeaLeaf prompt, driver and control checks. No API credentials needed."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drivers"))
from cpp.tealeaf_driver import TeaLeafDriver, tea

spec = importlib.util.spec_from_file_location("run_all", ROOT / "drivers/run-all.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def load(path):
    return json.loads((ROOT / path).read_text())


class NativeTeaLeafTests(unittest.TestCase):
    models = {"serial": "serial", "openmp": "omp", "cuda": "cuda"}

    def test_prompt_matches_collection_and_native_signature(self):
        for label, model in self.models.items():
            with self.subTest(model=model):
                entry, = load(f"prompts/tealeaf-{label}-prompts.json")
                self.assertEqual(entry["parallelism_model"], model)
                self.assertNotIn("outputs", entry)
                self.assertIn(entry, load(f"prompts/{label}-prompts.json"))
                raw = ROOT / "prompts/raw/tealeaf" / entry["name"] / model
                prefix = "#include <omp.h>\n\n" if model == "omp" else ""
                self.assertEqual(entry["prompt"], prefix + raw.read_text().rstrip())
                signature = entry["prompt"].splitlines()[-1]
                if model == "cuda":
                    self.assertEqual(signature, "__global__ void cg_calc_p(int x_inner, int y_inner, "
                                     "int halo_depth, double beta, const double *r, double *p) {")
                else:
                    self.assertEqual(signature, "void cg_calc_p(int x, int y, int halo_depth, "
                                     "double beta, double *p, const double *r) {")

    def test_native_driver_and_launch_configuration(self):
        configs = load("configs/launch_configs/tealeaf.json")
        sizes = load("configs/problem_sizes/problem_sizes.json")
        for label, model in self.models.items():
            with self.subTest(model=model):
                entry, = load(f"prompts/tealeaf-{label}-prompts.json")
                entry["outputs"] = ["#error dry run"]
                driver = runner.get_driver(entry, None, configs, {}, sizes, dry=True)
                self.assertIsInstance(driver, TeaLeafDriver)
                self.assertEqual(sizes[entry["name"]][model], sizes[entry["name"]]["kokkos"])
                result, = driver.test_all_outputs_in_prompt(entry)["outputs"]
                self.assertEqual(driver.backend, label)
                self.assertFalse(result["are_all_valid"])
                if model == "omp":
                    self.assertEqual([run["num_threads"] for run in result["runs"]], [1, 2, 4, 8, 16, 32])
                else:
                    self.assertEqual(len(result["runs"]), 1)

    def test_native_control_requires_exact_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tea.shutil, "which", return_value="/bin/nvcc"):
            build = Path(tmp)
            report = build / "native.out"
            for backend, model in self.models.items():
                with self.subTest(model=model):
                    cmd = tea.configure_command(build, None, backend, model)
                    self.assertIn(f"-DMODEL={model}", cmd)
                    self.assertNotIn("KOKKOS", str(cmd))
                    self.assertEqual(tea.application_command(build, report, model)[0].name, f"{model}-tealeaf")
                    report.write_text(f"Model:\n - Name:      {tea.NATIVE_NAME[model]}\n"
                                      "check_result = 1\nProblem: 10x10@10\n"
                                      "Expected 12\nActual 12\nOutcome: PASSED\n")
                    for other in self.models.values():
                        self.assertEqual(tea.read_report(report, backend, True, other)[0], model == other)
                    self.assertFalse(tea.read_report(report, backend, True)[0])


if __name__ == "__main__":
    unittest.main()
