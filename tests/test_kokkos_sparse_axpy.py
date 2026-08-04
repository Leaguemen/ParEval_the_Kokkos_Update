import json
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PROMPT = REPO_ROOT / "prompts" / "raw" / "sparse_la" / "48_sparse_la_sparse_axpy" / "kokkos"
HARNESS = REPO_ROOT / "drivers" / "cpp" / "benchmarks" / "sparse_la" / "48_sparse_la_sparse_axpy" / "kokkos.cc"


class KokkosSparseAxpyTests(unittest.TestCase):
    def test_distributed_prompts_match_raw_prompt(self):
        expected = "#include <Kokkos_Core.hpp>\n\n" + RAW_PROMPT.read_text()
        for relative_path in (
            "prompts/kokkos-prompts.json",
            "prompts/generation-prompts.json",
        ):
            with self.subTest(path=relative_path):
                prompts = json.loads((REPO_ROOT / relative_path).read_text())
                prompt = next(
                    item
                    for item in prompts
                    if item["name"] == "48_sparse_la_sparse_axpy"
                    and item["parallelism_model"] == "kokkos"
                )
                self.assertEqual(prompt["prompt"].rstrip("\n"), expected.rstrip("\n"))

    def test_prompt_passes_views_by_value(self):
        prompt = RAW_PROMPT.read_text()
        self.assertIn(
            "Kokkos::View<const Element*> x, Kokkos::View<const Element*> y, "
            "Kokkos::View<double*> z",
            prompt,
        )
        self.assertNotIn("Kokkos::View<const Element*> &x", prompt)
        self.assertNotIn("Kokkos::View<double*> &z", prompt)

    def test_harness_uses_dense_host_outputs_and_portable_copies(self):
        harness = HARNESS.read_text()
        self.assertIn("std::vector<double> zHost", harness)
        self.assertIn("std::vector<double> correct(TEST_SIZE), test(TEST_SIZE)", harness)
        self.assertNotIn("std::vector<Element> correct(TEST_SIZE)", harness)
        self.assertIn("copyVectorToView(ctx->xHost, ctx->x)", harness)
        self.assertIn("copyVectorToView(xHost, x)", harness)
        self.assertIn("rand() % TEST_SIZE", harness)


if __name__ == "__main__":
    unittest.main()
