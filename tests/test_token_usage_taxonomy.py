import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "program_to_generate_codes" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generate_claude = load_script("generate_claude_tokens", "generate-claude.py")
generate_openai = load_script("generate_openai_tokens", "generate-openai.py")


class TokenUsageTaxonomyTests(unittest.TestCase):
    def test_claude_separates_thinking_from_visible_output(self):
        message = SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=70,
                output_tokens_details=SimpleNamespace(thinking_tokens=40),
            )
        )
        self.assertEqual(
            generate_claude.response_token_usage(message),
            {"input_tokens": 100, "output_tokens": 30, "inference_tokens": 40},
        )

    def test_openai_responses_usage(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=90,
                output_tokens=60,
                output_tokens_details=SimpleNamespace(reasoning_tokens=25),
            )
        )
        self.assertEqual(
            generate_openai._get_token_usage(response),
            {"input_tokens": 90, "output_tokens": 35, "inference_tokens": 25},
        )

    def test_openai_chat_completions_usage(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=80,
                completion_tokens=50,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=10),
            )
        )
        self.assertEqual(
            generate_openai._get_token_usage(response),
            {"input_tokens": 80, "output_tokens": 40, "inference_tokens": 10},
        )


if __name__ == "__main__":
    unittest.main()
