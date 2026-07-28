import importlib.util
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "program_to_generate_codes" / "generate-claude.py"
SPEC = importlib.util.spec_from_file_location("generate_claude", MODULE_PATH)
generate_claude = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generate_claude)


PROMPT = """#include <omp.h>

/* Compute a value. */
double computeValue(int x) {"""


class ClaudePostprocessTests(unittest.TestCase):
    def test_preserves_complete_function(self):
        output = "double computeValue(int x) {\n    return x * 2;\n}"
        self.assertEqual(generate_claude.postprocess(PROMPT, output), output)

    def test_wraps_body_only_response_with_prompt_signature(self):
        output = "return x * 2;\n}"
        self.assertEqual(
            generate_claude.postprocess(PROMPT, output),
            "double computeValue(int x) {\nreturn x * 2;\n}",
        )

    def test_removes_fence_before_normalizing(self):
        output = "```cpp\nreturn x * 2;\n}\n```"
        self.assertTrue(
            generate_claude.postprocess(PROMPT, output).startswith(
                "double computeValue(int x) {"
            )
        )

    def test_repeated_prompt_becomes_complete_function(self):
        output = PROMPT + "\n    return x * 2;\n}"
        self.assertEqual(
            generate_claude.postprocess(PROMPT, output),
            "double computeValue(int x) {\nreturn x * 2;\n}",
        )

    def test_removes_repeated_includes_and_comments(self):
        output = """#include <omp.h>
#include <vector>

/* Compute a value. */
double computeValue(int x) {
    return x * 2;
}"""
        self.assertEqual(
            generate_claude.postprocess(PROMPT, output),
            "double computeValue(int x) {\n    return x * 2;\n}",
        )


if __name__ == "__main__":
    unittest.main()
