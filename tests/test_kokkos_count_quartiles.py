import json
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PROMPT = REPO_ROOT / "prompts" / "raw" / "histogram" / "24_histogram_count_quartile" / "kokkos"
HARNESS = REPO_ROOT / "drivers" / "cpp" / "benchmarks" / "histogram" / "24_histogram_count_quartile" / "kokkos.cc"


class KokkosCountQuartilesTests(unittest.TestCase):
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
                    if item["name"] == "24_histogram_count_quartile"
                    and item["parallelism_model"] == "kokkos"
                )
                self.assertEqual(prompt["prompt"].rstrip("\n"), expected.rstrip("\n"))

    def test_prompt_uses_current_atomic_api(self):
        prompt = RAW_PROMPT.read_text()
        self.assertIn("Kokkos::atomic_inc(&bins(index))", prompt)
        self.assertIn("deprecated Kokkos::atomic_increment", prompt)

    def test_harness_validates_four_bins_through_host_mirror(self):
        harness = HARNESS.read_text()
        self.assertIn("Kokkos::create_mirror_view_and_copy", harness)
        self.assertIn("j < correct.size()", harness)
        self.assertNotIn("j < 10", harness)
        self.assertIn("test_host(j)", harness)


if __name__ == "__main__":
    unittest.main()
