#!/usr/bin/env python3
"""Create one prompt JSON file for each requested ParEval backend."""

import argparse
import json
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent

# ParEval calls its OpenMP backend "omp". Accept the more descriptive spelling
# on the command line while preserving the name the user supplied in the output.
BACKEND_ALIASES = {
    "openmp": "omp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter generation-prompts.json into one JSON file per backend."
        )
    )
    parser.add_argument(
        "--backend",
        nargs="+",
        required=True,
        help="One or more backends, for example: serial kokkos cuda openmp",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=SCRIPT_DIR / "generation-prompts.json",
        help="Source prompt JSON (default: prompts/generation-prompts.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="Directory for generated files (default: prompts/)",
    )
    return parser.parse_args()


def load_prompts(input_path: Path) -> list[dict[str, Any]]:
    try:
        with input_path.open(encoding="utf-8") as input_file:
            prompts = json.load(input_file)
    except FileNotFoundError as error:
        raise SystemExit(f"Input file not found: {input_path}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"Invalid JSON in {input_path}: {error}") from error

    if not isinstance(prompts, list):
        raise SystemExit(f"Expected a JSON array in {input_path}")
    if not all(isinstance(prompt, dict) for prompt in prompts):
        raise SystemExit(f"Every item in {input_path} must be a JSON object")
    return prompts


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.input)
    available_backends = {
        prompt.get("parallelism_model")
        for prompt in prompts
        if isinstance(prompt.get("parallelism_model"), str)
    }

    requested_backends: list[tuple[str, str]] = []
    for supplied_name in args.backend:
        output_name = supplied_name.lower()
        dataset_name = BACKEND_ALIASES.get(output_name, output_name)
        if dataset_name not in available_backends:
            available = ", ".join(sorted(available_backends))
            raise SystemExit(
                f"Unknown backend '{supplied_name}'. Available backends: {available}, "
                "openmp (alias for omp)"
            )
        requested_backends.append((output_name, dataset_name))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for output_name, dataset_name in requested_backends:
        backend_prompts = [
            prompt
            for prompt in prompts
            if prompt.get("parallelism_model") == dataset_name
        ]
        output_path = args.output_dir / f"{output_name}-prompts.json"
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(backend_prompts, output_file, indent=2)
            output_file.write("\n")
        print(f"Wrote {len(backend_prompts)} prompts to {output_path}")


if __name__ == "__main__":
    main()
