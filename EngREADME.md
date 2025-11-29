# ParEval-uec

## Changes from Original ParEval

- Fixed issue 07
- Added analysis files

The original ParEval can be found on the `develop` branch

## How to Run ParEval

1. Prepare prompts in the `prompts/` directory
2. Compile the `main` function in `drivers/cpp/models/` by running `make`
3. Execute the shell script below to generate and run code:

```bash
source venv/bin/activate # Any python path will work
sh -e scripts/hoge.sh
```

Make sure to create a `results` directory.
Find the necessary dependencies yourself or ask ChatGPT about `hoge.sh`.

## ParEval Parameters

You probably won't need to modify files other than `scripts/hoge.sh`.
Key parameters you might want to adjust are listed below:

### `generate/generate-hoge.py`
- `model`: Model name
- `temperature`: Sampling temperature
- `num-samples-per-prompt`: Number of files to generate per problem
- `max-new-tokens`: Varies by model. Look this up when changing models.

### `drivers/run-all.py`
- `launch-configs`: Change parallelism levels
- `run-timeout`: Default is 60s

## Analysis

Use `jupyter-notebook` (or `vscode`).

### `analysis.ipynb`
View pass@k and error counts.
Generated code is saved to `results/code`.

### `time.ipynb`
View time-related analysis.
Shows strong scaling performance.

### `multiple.ipynb`
Compare pass@k across multiple temperatures.
Plans to add multi-model pass@k comparison.
Plans to add time comparison functionality.

## Features in Development
- `Makefile`: done
- Script for execution time analysis: not yet
- Script for code analysis using `Gemini`: not yet
- Some kind of checklist: not yet (might not create)

## Usage Example

Here's a basic workflow for generating and evaluating Kokkos code:

1. **Filter prompts for your target parallel model:**
```bash
python filter_prompts.py --models kokkos serial
```

2. **Generate code using OpenAI API:**
```bash
python generate/generate-openai.py \
    --model gpt-4o-2024-08-06 \
    --prompts kokkos-serial-prompts.json \
    --output kokkos_results.json \
    --max-prompts 10 \
    --num-samples-per-prompt 5
```

3. **Compile and run evaluation:**
```bash
make -C drivers/cpp/models/
python drivers/run-all.py --results-dir results/
```

4. **Analyze results:**
```bash
jupyter notebook analysis.ipynb
```

## Directory Structure

```
ParEval-uec/
├── prompts/                 # Problem prompts
│   ├── generation-prompts.json
│   └── ...
├── generate/                # Code generation scripts
│   ├── generate-openai.py
│   └── ...
├── drivers/                 # Compilation and execution
│   ├── cpp/models/
│   └── run-all.py
├── results/                 # Generated results
│   ├── code/
│   └── ...
├── scripts/                 # Execution scripts
│   └── hoge.sh
└── analysis/                # Jupyter notebooks
    ├── analysis.ipynb
    ├── time.ipynb
    └── multiple.ipynb
```