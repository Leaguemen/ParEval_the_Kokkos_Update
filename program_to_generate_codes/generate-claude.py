"""Get code-generation outputs from Anthropic's Claude API."""

from argparse import ArgumentParser
import json
import os
import re
import time
from typing import Optional

from dotenv import load_dotenv
from tqdm import tqdm

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None


load_dotenv()

SUPPORTED_MODELS = (
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-fable-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
)

SYSTEM_TEMPLATE = """You are a helpful coding assistant.
You are helping a programmer write a C++ function. Return the complete function,
including its declaration and opening and closing braces, in a markdown code block.
Never return only the function body. Do not repeat includes, comments, or any other
code, and do not write explanations.
"""

PROMPT_TEMPLATE = """Complete the C++ function {function_name}. Return the complete
function, starting with its declaration exactly as shown below. Do not return only
the function body or repeat the preceding includes and comments.


```cpp
{prompt}
```
"""


def get_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        choices=SUPPORTED_MODELS,
        help="The Claude model to use.",
    )
    parser.add_argument("-p", "--prompts", type=str, required=True, help="Path to prompts JSON.")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to output JSON.")
    parser.add_argument(
        "--api-key",
        type=str,
        help="Anthropic API key. If omitted, uses CLAUDE_API_KEY or ANTHROPIC_API_KEY.",
    )
    parser.add_argument("--max-requests", type=int, help="Stop after this many API requests.")
    parser.add_argument(
        "--max-tokens-per-second",
        type=float,
        help="Limit average input plus output tokens per second.",
    )
    parser.add_argument(
        "--max-requests-per-second",
        type=float,
        help="Limit average API requests per second.",
    )
    parser.add_argument("--dry", action="store_true", help="Print prompts without making requests.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite complete outputs already present in the output file.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--num-samples-per-prompt", type=int, default=20)
    return parser.parse_args()


GPU_FUNCTION_NAME_PATTERN = re.compile(r"__global__ void ([a-zA-Z0-9_]+)\(")
CPU_FUNCTION_NAME_PATTERN = re.compile(r"\s*[a-zA-Z_]+ ([a-zA-Z0-9_]+)\(")


def get_function_name(prompt: str, execution_model: str) -> str:
    if execution_model in ["cuda", "hip"]:
        match = GPU_FUNCTION_NAME_PATTERN.match(prompt.splitlines()[-1])
    else:
        match = CPU_FUNCTION_NAME_PATTERN.match(prompt.splitlines()[-1])
    if match is None:
        raise ValueError(f"Could not find function name in prompt: {prompt}")
    return match.group(1)


def get_api_key(explicit_key: Optional[str]) -> str:
    api_key = (
        explicit_key
        or os.getenv("CLAUDE_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
    )
    if not api_key:
        raise ValueError(
            "Claude API key not set. Pass --api-key or set CLAUDE_API_KEY "
            "(ANTHROPIC_API_KEY is also supported)."
        )
    return api_key


def postprocess(prompt: str, output: str) -> str:
    """Strip response formatting and always return a complete function."""
    output = output.strip()
    output = re.sub(r"^```(?:cpp|c\+\+)?\s*", "", output, count=1)
    output = re.sub(r"\s*```$", "", output, count=1)
    if output.startswith(prompt):
        output = output[len(prompt):]

    output = output.strip()
    signature = prompt.rstrip().splitlines()[-1].strip()
    function_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{$", signature)
    if function_match is None:
        raise ValueError(f"Could not extract function declaration from prompt: {prompt}")

    function_name = re.escape(function_match.group(1))
    complete_function = re.search(
        rf"^(?P<definition>[^\n;{{}}]*\b{function_name}\s*\([^;{{}}]*\)\s*\{{)",
        output,
        flags=re.MULTILINE,
    )
    if complete_function is None:
        # Some models treat the opening brace at the end of a ParEval prompt as
        # a request to continue the function. Restore that declaration so the
        # driver always receives the full-function format it expects.
        output = f"{signature}\n{output}"
    else:
        # Claude sometimes repeats the prompt's includes and comments before
        # the implementation. They are already supplied by ParEval, so retain
        # only the complete function definition.
        output = output[complete_function.start("definition"):]

    return output


def response_text(message) -> str:
    """Join all text blocks returned by the Messages API."""
    return "".join(
        block.text for block in message.content if getattr(block, "type", None) == "text"
    )


def response_tokens(message) -> int:
    usage = getattr(message, "usage", None)
    if usage is None:
        return 0
    return (getattr(usage, "input_tokens", 0) or 0) + (
        getattr(usage, "output_tokens", 0) or 0
    )


def restore_outputs(prompts, args):
    if args.overwrite or not os.path.exists(args.output):
        return

    with open(args.output, "r") as output_json:
        old_outputs = json.load(output_json)

    copy_count = 0
    for prompt in prompts:
        for old in old_outputs:
            if (
                old.get("prompt") == prompt["prompt"]
                and old.get("name") == prompt["name"]
                and old.get("parallelism_model") == prompt["parallelism_model"]
                and old.get("model") == args.model
                and len(old.get("outputs", [])) == args.num_samples_per_prompt
            ):
                for column in [
                    "model",
                    "temperature",
                    "top_p",
                    "do_sample",
                    "max_new_tokens",
                    "outputs",
                ]:
                    prompt[column] = old[column]
                copy_count += 1
                break
    print(f"Copied {copy_count} existing outputs.")


def write_outputs(path, prompts):
    with open(path, "w") as output_json:
        json.dump(prompts, output_json, indent=2)


def main():
    args = get_args()

    with open(args.prompts, "r") as prompts_json:
        prompts = json.load(prompts_json)

    restore_outputs(prompts, args)
    if not args.dry and Anthropic is None:
        raise SystemExit(
            "The Anthropic SDK is not installed. Run: pip install -r requirements.txt"
        )
    client = None if args.dry else Anthropic(api_key=get_api_key(args.api_key))

    request_counter = 0
    token_counter = 0
    rate_request_counter = 0
    rate_token_counter = 0
    rate_started = time.monotonic()
    stopped_early = False

    for prompt in tqdm(prompts, desc="Generating outputs"):
        if not args.overwrite and "outputs" in prompt:
            continue

        original_prompt = prompt["prompt"]
        function_name = get_function_name(
            original_prompt, prompt["parallelism_model"]
        )
        prompt_text = PROMPT_TEMPLATE.format(
            prompt=original_prompt, function_name=function_name
        )

        if args.dry:
            print("system", SYSTEM_TEMPLATE)
            print("prompt", prompt_text)
            continue

        prompt["model"] = args.model
        # Kept as result metadata for analysis/create-dataframe.py compatibility.
        # These are deliberately not sent to Anthropic's API.
        prompt["temperature"] = None
        prompt["top_p"] = None
        prompt["do_sample"] = False
        prompt["max_new_tokens"] = args.max_new_tokens
        generated = []

        for _ in range(args.num_samples_per_prompt):
            if args.max_requests is not None and request_counter >= args.max_requests:
                stopped_early = True
                break

            message = client.messages.create(
                model=args.model,
                system=SYSTEM_TEMPLATE,
                messages=[{"role": "user", "content": prompt_text}],
                max_tokens=args.max_new_tokens,
            )
            generated.append(postprocess(original_prompt, response_text(message)))

            used_tokens = response_tokens(message)
            request_counter += 1
            rate_request_counter += 1
            token_counter += used_tokens
            rate_token_counter += used_tokens

            elapsed = max(time.monotonic() - rate_started, 1e-9)
            token_rate = rate_token_counter / elapsed
            request_rate = rate_request_counter / elapsed
            token_wait = (
                rate_token_counter / args.max_tokens_per_second - elapsed
                if args.max_tokens_per_second
                else 0
            )
            request_wait = (
                rate_request_counter / args.max_requests_per_second - elapsed
                if args.max_requests_per_second
                else 0
            )
            wait_time = max(token_wait, request_wait, 0)
            if wait_time:
                time.sleep(wait_time)
                rate_started = time.monotonic()
                rate_request_counter = 0
                rate_token_counter = 0

        if generated:
            prompt["outputs"] = generated
            write_outputs(args.output, prompts)

        if stopped_early:
            print(f"Stopping after {request_counter} requests.")
            break

    print(f"Submitted {request_counter} requests.")
    print(f"Used {token_counter} tokens.")
    write_outputs(args.output, prompts)


if __name__ == "__main__":
    main()
