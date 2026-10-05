"""Load ParEval execution results and count correctness per generated sample."""

import json
from pathlib import Path

import pandas as pd


def sample_succeeded(output):
    """Require a build and successful validation in every recorded run."""
    runs = output.get("runs") or []
    return (
        output.get("did_build") is True
        and bool(runs)
        and all(
            run.get("did_run") is True
            and run.get("exit_code") == 0
            and run.get("is_valid") is True
            for run in runs
        )
    )


def load_result_dataframe(path, *, execution_model=None):
    """Load one result file, optionally filtering prompts by execution model.

    Each row is one generated sample. Nested runs, source, logs, and prompt
    metadata are retained. Failed builds stay in the correctness denominator.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        prompts = json.load(file)

    rows = []
    for prompt in prompts:
        if execution_model is not None and prompt["parallelism_model"] != execution_model:
            continue
        for output_idx, output in enumerate(prompt["outputs"]):
            if not isinstance(output, dict):
                raise ValueError(f"{path.name}: expected evaluated outputs, not source strings")
            rows.append({
                **{key: value for key, value in prompt.items() if key != "outputs"},
                **output,
                "source_file": path.name,
                "output_idx": output_idx,
                "success": sample_succeeded(output),
            })

    if not rows:
        raise ValueError(f"No matching generated samples in {path}")
    df = pd.DataFrame(rows)
    df["error"] = ~df["success"]
    return df


def load_result_dataframes(results_dir, pattern="*.json", *, execution_model=None):
    """Return a filename-to-dataframe mapping without pooling separate files."""
    paths = sorted(Path(results_dir).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern!r} in {results_dir}")
    return {
        path.name: load_result_dataframe(path, execution_model=execution_model)
        for path in paths
    }


def summarize_correctness(dataframes, *, group_by=None):
    """Count samples by file and optionally by columns such as problem_type.

    Accepts a mapping returned by load_result_dataframes, including filtered
    dataframes. Empty selections produce an empty summary with stable columns.
    """
    groups = [group_by] if isinstance(group_by, str) else list(group_by or [])
    rows = []
    for filename, df in dataframes.items():
        grouped = df.groupby(groups, dropna=False, sort=True) if groups else [((), df)]
        for keys, subset in grouped:
            if subset.empty:
                continue
            keys = keys if isinstance(keys, tuple) else (keys,)
            successes = int(subset["success"].sum())
            rows.append({
                "file": filename,
                **dict(zip(groups, keys)),
                "problems": subset["name"].nunique(),
                "total_samples": len(subset),
                "successes": successes,
                "errors": len(subset) - successes,
            })
    columns = ["file", *groups, "problems", "total_samples", "successes", "errors"]
    return pd.DataFrame(rows, columns=columns).set_index(["file", *groups])
