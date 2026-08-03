""" Get the model outputs from OpenAI's API.
    author: Daniel Nichols
    date: January 2024
"""
# std imports
from argparse import ArgumentParser
import json
import os
import re
import time
from dotenv import load_dotenv
from typing import Optional

# tpl imports
from tqdm import tqdm
from openai import OpenAI

load_dotenv()
""" Prompt template: """
#SYSTEM_TEMPLATE = """You are a helpful coding assistant.
#You are helping a programmer write a C++ function. Write the body of the function and put it in a markdown code block.
#Do not write any other code or explanations.
#"""
#
#PROMPT_TEMPLATE = """Complete the C++ function {function_name}. Only write the body of the function {function_name}.

SYSTEM_TEMPLATE = """You are a helpful coding assistant.
You are helping a programmer write a C++ function. Write the function and put it in a markdown code block.
Do not write any other code or explanations.
"""

PROMPT_TEMPLATE = """Complete the C++ function {function_name}.


```cpp
{prompt}
```
"""

#, choices=["gpt-4-1106-preview", "gpt-3.5-turbo-1106", "o1-preview-2024-09-12", "gpt-4o-2024-08-06","o3-2025-04-16","gpt-4.1-2025-04-14","gpt-4.5-preview-2025-02-27"]
def get_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True, help="The model to use.")
    parser.add_argument("-p", "--prompts", type=str, required=True, help="Path to prompts json")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to output json")
    parser.add_argument("--api-key", type=str, help="OpenAI API key. " +
        "If not provided, then uses environment variable OPENAI_API_KEY.")
    parser.add_argument("--openai-organization", type=str, help="OpenAI organization. " +
        "If not provided, then uses environment variable OPENAI_ORGANIZATION.")
    parser.add_argument("--max-requests", type=int, help="If provided, then only makes this many requests.")
    parser.add_argument("--max-tokens-per-second", help="Limit the rate of token generation.")
    parser.add_argument("--max-requests-per-second", help="Limit the rate of request generation.")
    parser.add_argument("--dry", action="store_true", help="If provided, then don't make any requests.")
    parser.add_argument("--overwrite", action="store_true", help="If provided, then overwrite outputs already in file.")
    parser.add_argument("--temperature", type=float, default=0.2, help="The temperature to use for sampling.")
    parser.add_argument("--top-p", type=float, default=0.95, help="The top p to use for sampling.")
    parser.add_argument("--max-new-tokens", type=int, default=128000, help="The maximum number of tokens to generate.")
    parser.add_argument("--num-samples-per-prompt", type=int, default=20, help="The number of samples to generate per prompt.")
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="none",
        choices=["none", "low", "medium", "high", "xhigh"],
        help="Reasoning effort for gpt-5/o-series models. "
             "Note: for gpt-5.1/5.2, temperature/top_p are only supported with effort='none'."
    )
    return parser.parse_args()


def get_env_var(name: str) -> str:
    """ Get an environment variable. """
    if name not in os.environ:
        raise ValueError(f"Environment variable {name} not set.")
    return os.environ.get(name)

GPU_FUNCTION_NAME_PATTERN = re.compile(r"__global__ void ([a-zA-Z0-9_]+)\(")
CPU_FUNCTION_NAME_PATTERN = re.compile(r"\s*[a-zA-Z_]+ ([a-zA-Z0-9_]+)\(")
def get_function_name(prompt: str, execution_model: str) -> str:
    if execution_model in ['cuda', 'hip']:
        match = GPU_FUNCTION_NAME_PATTERN.match(prompt.splitlines()[-1])
    else:
        match = CPU_FUNCTION_NAME_PATTERN.match(prompt.splitlines()[-1])
    if match is None:
        raise ValueError(f"Could not find function name in prompt: {prompt}")
    return match.group(1)

def get_max_tokens_per_second(model: str) -> Optional[int]:
    """ rates limites as of January 2024 """
    if model == "gpt-3.5-turbo-1106":
        tokens_per_minute = 60_000
        return tokens_per_minute / 60
    elif model == "gpt-4-1106-preview":
        tokens_per_minute = 150_000
        return tokens_per_minute / 60
    elif model == "o1-preview-2024-09-12":
        tokens_per_minute = 4_000_000
        return tokens_per_minute / 60
    elif model == "gpt-4o-2024-08-06":
        tokens_per_minute = 800_000
        return tokens_per_minute / 60
    # 無料枠
    elif model == "gpt-4.5-preview-2025-02-27" or model == "gpt-4.1-2025-04-14" or model == "o3-2025-04-16":
        tokens_per_minute = 2_000_000
        return tokens_per_minute / 60
    else:
        return None
    
def get_max_requests_per_second(model: str) -> Optional[int]:
    """ rates limites as of January 2024 """
    if model == "gpt-3.5-turbo-1106":
        requests_per_minute = 3_500
        return requests_per_minute / 60
    elif model == "gpt-4-1106-preview":
        requests_per_minute = 500
        return requests_per_minute / 60
    elif model == "o1-preview-2024-09-12":
        requests_per_minute = 5000
        return requests_per_minute / 60
    elif model == "gpt-4o-2024-08-06":
        requests_per_minute = 5_000
        return requests_per_minute / 60
    # 無料枠
    elif model == "gpt-4.5-preview-2025-02-27" or model == "gpt-4.1-2025-04-14" or model == "o3-2025-04-16":
        requests_per_minute = 10_000
        return requests_per_minute / 60
    else:
        return None

def get_max_requests_per_day(model: str) -> Optional[int]:
    """ rates limites as of January 2024 """
    if model == "gpt-3.5-turbo-1106":
        return 10_000
    elif model == "gpt-4-1106-preview":
        return 10_000
    elif model == "gpt-4o-2024-08-06":
        return 100_000_000
    elif model == "o1-preview-2024-09-12":
        return 100_000_000
    elif model == "gpt-4.5-preview-2025-02-27" or model == "gpt-4.1-2025-04-14" or model == "o3-2025-04-16":
        tokens_per_minute = 10_000
        return tokens_per_minute / 60
    else:
        return None

def postprocess(prompt: str, output: str) -> str:
    """ Postprocess the output. """
    # remove leading ```, ```cpp, and trailing ```
    output = output.strip().lstrip("```cpp").lstrip("```").rstrip("```")

    # remove prompt if it included it
    if output.startswith(prompt):
        output = output[len(prompt):]

    return output

def _supports_sampling_for_gpt5(reasoning_effort: str) -> bool:
    # GPT-5.1/5.2: temperature/top_p only supported when reasoning effort is "none"
    return reasoning_effort == "none"

def _value(obj, name, default=0):
    """Read one SDK field from either an object or a dictionary."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _get_token_usage(obj) -> dict:
    """Return mutually exclusive input, visible-output, and reasoning counts."""
    usage = getattr(obj, "usage", None)
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "inference_tokens": 0}

    # Responses uses input/output_tokens; Chat Completions uses
    # prompt/completion_tokens. In both APIs reasoning is included in the
    # provider's output count, so subtract it to obtain visible output tokens.
    input_tokens = (_value(usage, "input_tokens", None)
                    or _value(usage, "prompt_tokens", 0) or 0)
    billed_output_tokens = (_value(usage, "output_tokens", None)
                            or _value(usage, "completion_tokens", 0) or 0)
    details = (_value(usage, "output_tokens_details", None)
               or _value(usage, "completion_tokens_details", None))
    inference_tokens = _value(details, "reasoning_tokens", 0) or 0
    return {
        "input_tokens": input_tokens,
        "output_tokens": max(billed_output_tokens - inference_tokens, 0),
        "inference_tokens": inference_tokens,
    }


def _add_token_usage(total: dict, usage: dict) -> None:
    for category in total:
        total[category] += usage[category]

def main():
    args = get_args()

    # get the prompts
    with open(args.prompts, 'r') as prompts_json:
        prompts = json.load(prompts_json)

    # read in outputs
    if not args.overwrite and os.path.exists(args.output):
        with open(args.output, 'r') as output_json:
            outputs = json.load(output_json)

        # copy existing outputs into prompts
        copy_count = 0
        for prompt in prompts:
            for o in outputs:
                if o["prompt"] == prompt["prompt"] and \
                   o["name"] == prompt["name"] and \
                   o["parallelism_model"] == prompt["parallelism_model"] and \
                   "outputs" in o and \
                   "token_usage" in o and \
                   len(o["outputs"]) == args.num_samples_per_prompt and \
                   o["temperature"] == args.temperature and \
                   o["top_p"] == args.top_p:
                    for col in ["temperature", "top_p", "do_sample", "max_new_tokens", "token_usage", "outputs"]:
                        prompt[col] = o[col]
                    copy_count += 1
                    break
        print(f"Copied {copy_count} existing outputs.")

    # get the keys
    api_key = args.api_key or get_env_var("OPENAI_API_KEY")
    organization = args.openai_organization or get_env_var("OPENAI_ORGANIZATION")

    # create the client
    client = OpenAI(api_key=api_key, organization=organization)

    # generation metadata
    MAX_TOKENS_PER_SECOND = args.max_tokens_per_second or get_max_tokens_per_second(args.model)
    MAX_REQUESTS_PER_SECOND = args.max_requests_per_second or get_max_requests_per_second(args.model)
    MAX_REQUESTS = args.max_requests or get_max_requests_per_day(args.model)

    # generate outputs
    request_counter = 0
    request_rate_counter = 0
    token_counter = 0
    token_rate_counter = 0
    token_timer = time.time()
    request_timer = time.time()
    for prompt in tqdm(prompts, desc="Generating outputs"):
        # see if we can skip this
        if not args.overwrite and "outputs" in prompt:
            continue

        # get the prompt
        original_prompt = prompt["prompt"]
        function_name = get_function_name(original_prompt, prompt["parallelism_model"])
        prompt_text = PROMPT_TEMPLATE.format(prompt=original_prompt, function_name=function_name)

        # generate the outputs
        if args.dry:
            print("system", SYSTEM_TEMPLATE)
            print("prompt", prompt_text)
            continue

        # set metadata
        prompt["temperature"] = args.temperature
        prompt["top_p"] = args.top_p
        prompt["do_sample"] = True
        prompt["max_new_tokens"] = args.max_new_tokens
        prompt_token_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "inference_tokens": 0,
        }

        # generate the outputs
        if args.model.startswith("gpt-5"):
            # Responses API (recommended for GPT-5 family)
            outputs = []
            for _ in range(args.num_samples_per_prompt):
                req = dict(
                    model=args.model,
                    instructions=SYSTEM_TEMPLATE,
                    input=prompt_text,
                    max_output_tokens=args.max_new_tokens,
                    reasoning={"effort": args.reasoning_effort},
                )

                # Only include sampling knobs when allowed
                if _supports_sampling_for_gpt5(args.reasoning_effort):
                    req["temperature"] = args.temperature
                    req["top_p"] = args.top_p

                resp = client.responses.create(**req)

                # The migration guide demonstrates reading text via response.output_text
                # (Python SDK convenience property).
                out_text = getattr(resp, "output_text", None)
                if out_text is None:
                    # Fallback (rare): if SDK returns a dict-like structure
                    out_text = str(resp)

                outputs.append(out_text)

                # token accounting
                usage = _get_token_usage(resp)
                _add_token_usage(prompt_token_usage, usage)
                used_tokens = sum(usage.values())
                token_counter += used_tokens
                token_rate_counter += used_tokens

            outputs = [postprocess(original_prompt, o) for o in outputs]
            prompt["outputs"] = outputs
            prompt["token_usage"] = prompt_token_usage

        else:
            # Your existing chat.completions path for older models
            completion = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": SYSTEM_TEMPLATE},
                    {"role": "user", "content": prompt_text}
                ],
                max_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                stream=False,
                n=args.num_samples_per_prompt
            )
            outputs = [c.message.content for c in completion.choices]
            outputs = [postprocess(original_prompt, o) for o in outputs]
            prompt["outputs"] = outputs

            usage = _get_token_usage(completion)
            _add_token_usage(prompt_token_usage, usage)
            prompt["token_usage"] = prompt_token_usage
            used_tokens = sum(usage.values())
            token_counter += used_tokens
            token_rate_counter += used_tokens
        # check if we should stop
        if MAX_REQUESTS is not None and request_counter >= MAX_REQUESTS:
            print(f"Stopping after {request_counter} requests.")
            break
    
        # check if we should sleep
        tokens_per_second = token_rate_counter / (time.time() - token_timer)
        if MAX_TOKENS_PER_SECOND is not None and tokens_per_second > (MAX_TOKENS_PER_SECOND*0.9):
            sleep_time = 30
            print(f"Sleeping for {sleep_time} seconds.")
            time.sleep(sleep_time)
            token_timer = time.time()
            token_rate_counter = 0
        
        requests_per_second = request_rate_counter / (time.time() - request_timer)
        if MAX_REQUESTS_PER_SECOND is not None and requests_per_second > (MAX_REQUESTS_PER_SECOND*0.95):
            sleep_time = 60
            print(f"Sleeping for {sleep_time} seconds.")
            time.sleep(sleep_time)
            request_timer = time.time()
            request_rate_counter = 0

        # write intermediate outputs
        with open(args.output, 'w') as output_json:
            json.dump(prompts, output_json, indent=2)

    # summary stats
    print(f"Submitted {request_counter} requests.")
    print(f"Used {token_counter} tokens.")

    # write outputs
    with open(args.output, 'w') as output_json:
        json.dump(prompts, output_json, indent=2)
    

if __name__ == "__main__":
    main()
