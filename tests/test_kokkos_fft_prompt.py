import json
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PROMPT = REPO_ROOT / "prompts" / "raw" / "fft" / "05_fft_inverse_fft" / "kokkos"
DRIVER_ROOT = REPO_ROOT / "drivers"
sys.path.insert(0, str(DRIVER_ROOT))

from cpp.cpp_driver_wrapper import CppDriverWrapper


class KokkosFftPromptTests(unittest.TestCase):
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
                    if item["name"] == "05_fft_inverse_fft"
                    and item["parallelism_model"] == "kokkos"
                )
                self.assertEqual(prompt["prompt"], expected.rstrip("\n"))
                self.assertFalse(prompt["prompt"].endswith("\n"))

    def test_fft_has_an_implementation(self):
        prompt = RAW_PROMPT.read_text()
        self.assertIn(
            "void fft(Kokkos::View<Kokkos::complex<double>*> &x) {",
            prompt,
        )
        self.assertNotIn(
            "void fft(Kokkos::View<Kokkos::complex<double>*> &x);",
            prompt,
        )

    def test_trailing_newline_does_not_leave_ifft_open(self):
        prompt = "#include <Kokkos_Core.hpp>\n\n" + RAW_PROMPT.read_text()
        wrapper = object.__new__(CppDriverWrapper)
        patched = wrapper.patch_prompt(prompt)
        self.assertTrue(
            patched.endswith(
                "// void ifft(Kokkos::View<Kokkos::complex<double>*> &x) {"
            )
        )
        self.assertNotIn(
            "\nvoid ifft(Kokkos::View<Kokkos::complex<double>*> &x) {\n// ",
            patched,
        )


if __name__ == "__main__":
    unittest.main()
