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
from typing import Optional
import shutil
import agent_settings

# tpl imports
from tqdm import tqdm
from openai import OpenAI

""" Prompt template: """
# SYSTEM_TEMPLATE
# SYSTEM_TEMPLATE IS USED BY AGEND, SO, WE WRITE IN THE SYSTEM_TEMPLATE


PROMPT = """
Complete the C++ function {function_name} in the file 'generated-code.hpp'.
Write the function in the file 'generated-code.hpp'.
"""

def get_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("-a", "--agent", choices=["codex"], required=True, help="The agent to use.")
    parser.add_argument("-m", "--model", choices=["gpt-4-1106-preview", "gpt-3.5-turbo-1106", "o1-preview-2024-09-12", "gpt-4o-2024-08-06","o3-2025-04-16","gpt-4.1-2025-04-14","gpt-4.5-preview-2025-02-27"], required=True, help="The model to use.")
    parser.add_argument("-p", "--prompts", type=str, required=True, help="Path to prompts json")
    parser.add_argument("--prompt-type", type=str, required=True,choices=["original", "only_code", "with_make"])
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to output json")
    parser.add_argument("--max-requests-per-second", help="Limit the rate of request generation.",type=int, default=1200)
    parser.add_argument("--api-key", type=str, help="OpenAI API key. " +
        "If not provided, then uses environment variable OPENAI_API_KEY.")
    parser.add_argument("--openai-organization", type=str, help="OpenAI organization. " +
        "If not provided, then uses environment variable OPENAI_ORGANIZATION.")
    parser.add_argument("--dry", action="store_true", help="If provided, then don't make any requests.")
    parser.add_argument("--overwrite", action="store_true", help="If provided, then overwrite outputs already in file.")
    parser.add_argument("--temperature", type=float, default=-1, help="The temperature to use for sampling.")
    parser.add_argument("--top-p", type=float, default=-1, help="The top p to use for sampling.")
    parser.add_argument("--max-new-tokens", type=int, default=-1, help="The maximum number of tokens to generate.")
    parser.add_argument("--num-samples-per-prompt", type=int, default=-1, help="The number of samples to generate per prompt.")
    return parser.parse_args()


def get_env_var(name: str) -> str:
    """ Get an environment variable. """
    if name not in os.environ:
        raise ValueError(f"Environment variable {name} not set.")
    return os.environ[name]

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


#def postprocess(prompt: str, output: str) -> str:
#    """ Postprocess the output. """
#    # remove leading ```, ```cpp, and trailing ```
#    output = output.strip().lstrip("```cpp").lstrip("```").rstrip("```")
#
#    # remove prompt if it included it
#    if output.startswith(prompt):
#        output = output[len(prompt):]
#
#    return output

def copy_file( problem_type: str, problem_name: str) -> None:
    """drivers/cpp/benchmarks から baseline.hpp, cpu.cc, mpi-driver.o を problem_name ディレクトリにコピーする"""
    src_dir = os.path.join( "drivers", "cpp", "benchmarks", problem_type, problem_name)
    dst_dir = os.path.join("workspace", problem_name)
    os.makedirs(dst_dir, exist_ok=True)
    for fname in ["baseline.hpp", "cpu.cc"]:
        shutil.copy(os.path.join(src_dir, fname), os.path.join(dst_dir, fname))

def delete_dir( problem_name: str) -> None:
    """作成したディレクトリを消す"""
    try:
        shutil.rmtree( "workspace" )
    except:
        raise Exception( "workspace is not found, maybe agent exec cd command" )
    return

def main():
    args = get_args()
    root_dir = os.getcwd()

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
                   len(o["outputs"]) == args.num_samples_per_prompt and \
                   o["temperature"] == args.temperature and \
                   o["top_p"] == args.top_p:
                    for col in ["temperature", "top_p", "do_sample", "max_new_tokens", "outputs"]:
                        prompt[col] = o[col]
                    copy_count += 1
                    break
        print(f"Copied {copy_count} existing outputs.")

    # get the keys
    openai_api_key = args.api_key or get_env_var("OPENAI_API_KEY")
    openai_organization = args.openai_organization or get_env_var("OPENAI_ORGANIZATION")

    # generation metadata
    MAX_REQUESTS_PER_SECOND = args.max_requests_per_second or 1200

    # generate outputs
    request_counter = 0
    request_rate_counter = 0
    token_counter = 0
    token_rate_counter = 0
    token_timer = time.time()
    request_timer = time.time()
    for prompt in tqdm(prompts, desc="Generating outputs"):
        os.chdir(root_dir)

        # see if we can skip this
        if not args.overwrite and "outputs" in prompt:
            continue


        # generate the outputs
        if args.dry:
            print("prompt", prompt_text)
            continue

        # set metadata
        prompt["temperature"] = args.temperature
        prompt["top_p"] = args.top_p
        prompt["do_sample"] = True
        prompt["max_new_tokens"] = args.max_new_tokens


        # copy file
        os.chdir(root_dir)
        woriking_dir = os.path.join(root_dir, "workspace" )
        os.makedirs(woriking_dir, exist_ok=True)
        agent_settings.Files_of_compile.get_files_of_compile(args.prompt_type, root_dir, woriking_dir, prompt["problem_type"], prompt["name"], prompt["parallelism_model"])
        os.chdir(woriking_dir)

        # select agent
        agent = agent_settings.AgentManager.create_agent( args.agent, args.model, openai_api_key, openai_organization )

        # get the prompt
        original_prompt = prompt["prompt"]
        function_name = get_function_name(original_prompt, prompt["parallelism_model"])
        user_prompt = agent_settings.Prompt.get_prompt(args.prompt_type, function_name, original_prompt, woriking_dir)

        # generate
        agent.generate( user_prompt )

        # return to root directory
        # it is possible that cd is called in the agent
        os.chdir(root_dir)
        if os.path.exists(os.path.join("workspace", "generated-code.hpp")):
            with open(os.path.join("workspace", "generated-code.hpp"), "r") as f:
                generate_code = f.read()
        else:
            generate_code = "fail to generate"
        outputs = [generate_code]
        prompt["outputs"] = outputs

        delete_dir(prompt["name"])

        request_counter += 1
        request_rate_counter += 1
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