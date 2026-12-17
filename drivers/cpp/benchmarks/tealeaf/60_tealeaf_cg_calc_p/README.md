# TeaLeaf cg_calc_p in ParEval

Run from the ParEval root with the Python dependencies installed. Each
single-problem JSON below contains the same TeaLeaf entry as its corresponding
full ParEval prompt collection.

| Implementation | Prompt | `--include-models` | TeaLeaf reference |
| --- | --- | --- | --- |
| Native Serial | [serial](../../../../../prompts/tealeaf-serial-prompts.json) | `serial` | [Serial](../../../../../revision/TeaLeaf/src/serial/cg_calc_p.hpp) |
| Native OpenMP | [openmp](../../../../../prompts/tealeaf-openmp-prompts.json) | `omp` | [OpenMP](../../../../../revision/TeaLeaf/src/omp/cg_calc_p.hpp) |
| Native CUDA | [cuda](../../../../../prompts/tealeaf-cuda-prompts.json) | `cuda` | [CUDA](../../../../../revision/TeaLeaf/src/cuda/cg_calc_p.hpp) |
| Kokkos | [kokkos](../../../../../prompts/tealeaf-kokkos-prompts.json) | `kokkos` | [Kokkos](../../../../../revision/TeaLeaf/src/kokkos/cg_calc_p_original.hpp) |

## Native generation

Generate distinct implementations for the three native programming models.
Serial and OpenMP take full grid dimensions and host pointers in `p, r` order.
CUDA takes interior dimensions and device pointers in `r, p` order. TeaLeaf
launches a one-dimensional grid of 256-thread blocks. All three update the same
interior cells. The native builds use TeaLeaf's C++17, OpenMP and CUDA build
settings. CUDA requires `nvcc` on PATH and a compatible GPU (default `sm_86`).

The Bash loop below makes paid API calls for five samples per model and
programming model. Set up credentials as described below. To run only one
provider, remove the other generator invocation. For a preview use `--dry`
with temporary output paths because the generators still write JSON.

```bash
source .venv/bin/activate
mkdir -p llm_generated_codes
for target in serial openmp cuda; do
  python3 program_to_generate_codes/generate-openai.py \
    --model gpt-5.6-sol --prompts "prompts/tealeaf-${target}-prompts.json" \
    --output "llm_generated_codes/tealeaf-${target}-gpt.json" \
    --num-samples-per-prompt 5 --reasoning-effort medium --max-new-tokens 16384

  python3 program_to_generate_codes/generate-claude.py \
    --model claude-opus-5 --prompts "prompts/tealeaf-${target}-prompts.json" \
    --output "llm_generated_codes/tealeaf-${target}-claude.json" \
    --num-samples-per-prompt 5 --reasoning-effort medium --max-new-tokens 16384
done
```

## Native evaluation

Each input file supplies the programming model. Run this in an isolated
environment with the required hardware. The commands write six separate
result files and leave existing Kokkos and general ParEval results untouched.
Rerunning replaces the named TeaLeaf result files.

```bash
mkdir -p results_after_running/as_json
for provider in gpt claude; do
  for target in serial openmp cuda; do
    name="tealeaf-${target}-${provider}"
    python3 drivers/run-all.py \
      --input_json "llm_generated_codes/${name}.json" \
      --output "results_after_running/as_json/${name}.json" \
      --problem 60_tealeaf_cg_calc_p \
      --launch-configs configs/launch_configs/tealeaf.json \
      --problem-sizes configs/problem_sizes/problem_sizes.json \
      --build-timeout 900 --run-timeout 300 --log-build-errors --yes-to-all
  done
done
```

For the 32-thread-only OpenMP configuration used in the existing native
`*-real.json` results, select `configs/launch_configs/launch_config_rerun.json`.
For the full thread sweep, use `tealeaf.json` as above.

## Kokkos generation

Choose one command and set the model variable to a model supported by that
generator. Supply the usual API credentials. The OpenAI script reads
`OPENAI_API_KEY` and `OPENAI_ORGANIZATION`. The Claude script reads
`CLAUDE_API_KEY` or `ANTHROPIC_API_KEY`. Add `--dry` to inspect the prompt
without making API calls.

```bash
python3 program_to_generate_codes/generate-openai.py \
  --model "$OPENAI_MODEL" --num-samples-per-prompt 1 \
  --prompts prompts/tealeaf-kokkos-prompts.json --output tealeaf-generated.json
```

```bash
python3 program_to_generate_codes/generate-claude.py \
  --model "$CLAUDE_MODEL" --num-samples-per-prompt 1 \
  --prompts prompts/tealeaf-kokkos-prompts.json --output tealeaf-generated.json
```

Use separate generated files and result names when testing multiple models.
Keep the generated JSON unchanged across backends. The driver uses each
`outputs` string verbatim. TeaLeaf supplies the declaration, Kokkos headers and
`KView` alias.

## Kokkos evaluation

The [TeaLeaf setup guide](../../../../../revision/TeaLeaf/comparison/README.md)
covers the Serial-only build, OpenMP installation and CUDA requirements.
This case defaults to the same installations as the standalone comparison.
To override them, set `PAREVAL_KOKKOS_SERIAL_ROOT`, `PAREVAL_KOKKOS_OPENMP_ROOT`
or `PAREVAL_KOKKOS_CUDA_ROOT` to an absolute installation path.

```bash
for backend in Serial openMP CUDA; do
  python3 drivers/run-all.py --input_json tealeaf-generated.json \
    --output "tealeaf-${backend}.json" --include-models kokkos \
    --problem 60_tealeaf_cg_calc_p --kokkos-build "$backend" \
    --launch-configs configs/launch_configs/tealeaf.json --yes-to-all
done
```

## Shared validation and timing

The TeaLeaf launch file runs Serial once, OpenMP with 1, 2, 4, 8, 16 and
32 threads, and CUDA on device 0. Run generated code in an isolated environment. The first build
includes TeaLeaf and defaults to a 900-second build timeout. The runner checks
the original application before testing any submissions. It links one compiled
submission into the selected ParEval driver and the replacement CG solver.

## Read the results

Each output has its usual ParEval `did_build` and `are_all_valid` fields.
The latter requires both checks at every launch configuration. Include
`is_source_valid` in scoring to enforce ParEval's OpenMP pragma check. Inspect
each entry of `runs` for the following fields.

- `kernel_passed` covers six deterministic grids against the matching TeaLeaf
  reference in the table above. Each kernel starts with the same input values.
  Interior error must be at most `1e-12 + 1e-12 * abs(expected)`.
  Halo values of p and all of r must be unchanged. See `run_stdout` for cell counts.
- `application_passed` requires both applications to pass TeaLeaf's reference
  check on `tea_bm_1.in` (10×10, 10 steps) and the candidate to agree within
  0.001% of the original. The run includes `expected`, `original_actual` and
  `candidate_actual`.
- `runtime` measures the generated kernel in seconds. Use
  `original_native_runtime` for the matching native reference and
  `original_kokkos_runtime` for the Kokkos reference. Divide that reference
  time by `runtime` to compute speedup on the same backend and thread count.
  Both timings use a 2048×2048 grid with a two-cell halo, averaged over
  30 iterations for native OpenMP and five for the other drivers. Application
  runs and input resets are outside the timed region.
- ParEval also records `best_sequential_runtime` at the output level for
  TeaLeaf's plain serial C++ implementation.

Count each generated sample once per backend, including failed candidate builds.
A setup or control error stops the evaluation. Resolve it and rerun the same
input. Exclude demonstration fixtures from model scores.
