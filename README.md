# ParEval: Kokkos Update

This repository is an experimental fork of
[ParEval](https://github.com/parallelcodefoundry/ParEval), a benchmark for
evaluating LLM-generated parallel programs. This fork extends the C++ benchmark
workflow to generate, compile, run, and analyze Kokkos solutions on OpenMP and
CUDA backends.

## How This Fork Differs from Regular ParEval

Regular ParEval evaluates several programming models, including serial C++,
OpenMP, MPI, CUDA, and HIP. This fork keeps that foundation and adds a
Kokkos-focused workflow:

- Kokkos prompts and Kokkos benchmark implementations for the ParEval problems.
- Separate Kokkos model drivers for OpenMP and CUDA.
- Runtime selection of the Kokkos build with `--kokkos-build openMP` or
  `--kokkos-build CUDA`.
- Kokkos-specific build and launch configuration.
- Backend reporting in run results so the active default execution space can be
  checked.
- Additional notebooks and preprocessing utilities for local experiments.
- A correction to benchmark 07 (`fftConjugate`) inherited from this fork's
  earlier work.

This is a research fork and may contain experiment-specific files and generated
results that are not part of upstream ParEval.

## Current Status and Planned Work

The current repository can generate and evaluate Kokkos code. The following
research features are planned but **are not implemented yet**:

- A metric and analysis workflow for calculating Kokkos performance
  portability across different hardware and execution backends.
- Experiments comparing different methods for optimizing LLM token usage,
  including their effects on generated-code quality, cost, and performance.

Results produced today should therefore not be interpreted as a complete
performance-portability or token-optimization evaluation.

## Requirements

- Python 3 and `venv`
- A C++20 compiler
- CMake
- OpenMP for CPU Kokkos runs
- CUDA Toolkit and an NVIDIA GPU for CUDA Kokkos runs
- Git submodule support

Create the Python environment and initialize Kokkos:

```bash
git submodule update --init --recursive
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

### Build Kokkos for OpenMP

```bash
cmake -S tpl/kokkos -B tpl/kokkos/build \
  -DKokkos_ENABLE_OPENMP=ON \
  -DKokkos_ENABLE_SERIAL=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build tpl/kokkos/build --parallel
```

An external Kokkos installation can be selected with
`PAREVAL_KOKKOS_OPENMP_ROOT`. For CUDA, set `PAREVAL_KOKKOS_CUDA_ROOT` to a
CUDA-enabled Kokkos installation. The repository also contains the
experiment's bundled CUDA Kokkos package under `tpl/cudaKokkos`.

## Common Commands

Run commands from the repository root unless stated otherwise.

### Inspect command-line options

```bash
python3 program_to_generate_codes/generate.py --help
python3 program_to_generate_codes/generate-openai.py --help
python3 drivers/run-all.py --help
python3 analysis/create-dataframe.py --help
python3 analysis/metrics.py --help
```

### Generate code with a local or Hugging Face model

```bash
python3 program_to_generate_codes/generate.py \
  --prompts prompts/kokkos-prompts.json \
  --model MODEL_NAME_OR_PATH \
  --output generated-outputs.json \
  --num_samples_per_prompt 5 \
  --max_new_tokens 1024 \
  --prompted
```

This generally requires a GPU for practical generation speed. See
`program_to_generate_codes/README.md` for caching, restart, and model-specific
options.

### Generate code with the OpenAI API

Set `OPENAI_API_KEY`, then run:

```bash
python3 program_to_generate_codes/generate-openai.py \
  --model MODEL_NAME \
  --prompts prompts/kokkos-prompts.json \
  --output generated-outputs.json \
  --num-samples-per-prompt 5
```

Generation calls a paid external API. Use `--dry` to inspect the workload
without sending requests.

### Evaluate generated Kokkos code on OpenMP

```bash
python3 drivers/run-all.py --input_json generated-outputs.json \
  --output results-openmp.json \
  --include-models kokkos \
  --kokkos-build openMP \
  --yes-to-all
```

### Evaluate generated Kokkos code on CUDA

```bash
python3 drivers/run-all.py --input_json generated-outputs.json \
  --output results-cuda.json \
  --include-models kokkos \
  --kokkos-build CUDA \
  --yes-to-all
```

The default launch, build, and problem-size settings are in `configs/`. Use
`--dry` to validate an evaluation setup without compiling or running samples.
Use `--problem NAME` to run one benchmark, and adjust `--build-timeout` or
`--run-timeout` for slower systems.

### Run the repository tests

```bash
python3 -m unittest discover -s tests -v
```

### Analyze evaluation results

```bash
python3 analysis/create-dataframe.py results-openmp.json \
  --output results-openmp.csv
python3 analysis/metrics.py results-openmp.csv \
  --output metrics-openmp.csv
```

The analysis scripts calculate the existing ParEval metrics such as pass@k,
build@k, efficiency@k, and speedup@k. They do not yet calculate Kokkos
performance portability. The root notebooks (`analysis.ipynb`, `time.ipynb`,
and `multiple.ipynb`) support additional exploratory analysis.

## Repository Layout

```text
analysis/                    Result conversion and metric scripts
configs/                     Build, launch, and problem-size configuration
drivers/                     Compilation, execution, and benchmark drivers
program_to_generate_codes/   Local-model and API generation scripts
prompts/                     ParEval and Kokkos prompt datasets
tests/                       Backend-selection tests
tpl/                         Kokkos submodule and bundled experiment builds
```

For more detail, see the READMEs in `drivers/`,
`program_to_generate_codes/`, `prompts/`, and `analysis/`.
