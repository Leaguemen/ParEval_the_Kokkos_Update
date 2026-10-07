"""Shared task, output, and run DataFrames for the analysis notebooks."""

import json
from pathlib import Path

import pandas as pd


DEFAULT_DATA_DIRECTORY = (
    Path(__file__).resolve().parents[1]
    / "results_after_running/as_json/kokkos-rerun-20261006-103721-542249"
)


def handle_nulls(df):
    text_columns = [
        "source_file", "backend", "family", "version", "name",
        "problem_type", "parallelism_model", "model_reported",
    ]
    index_columns = ["task_idx", "output_idx", "run_idx"]
    flag_columns = ["did_build", "are_all_valid", "are_any_valid", "tle", "did_run", "is_valid"]
    integer_columns = index_columns + ["exit_code", "num_threads", "device_id"]
    runtime_columns = ["runtime", "best_sequential_runtime"]

    dtypes = (
        dict.fromkeys(text_columns, "string")
        | dict.fromkeys(flag_columns, "boolean")
        | dict.fromkeys(integer_columns, "Int64")
        | dict.fromkeys(runtime_columns, "Float64")
    )
    df = df.astype({column: dtypes[column] for column in df.columns})
    required = [
        column for column in text_columns + index_columns
        if column in df.columns and column != "model_reported"
    ]
    missing = df[required].isna().sum()
    if missing.any():
        raise ValueError(f"Missing required identifiers/metadata: {missing[missing.gt(0)].to_dict()}")

    df["model_reported"] = df["model_reported"].fillna("not_reported")
    return df


def load_dataframes(data_directory=None):
    """Return fresh (tasks, outputs, runs) with the shared nullable dtypes."""
    data_directory = (
        DEFAULT_DATA_DIRECTORY if data_directory is None else Path(data_directory)
    )
    result_files = sorted(
        path for path in data_directory.glob("*.json") if path.name != "manifest.json"
    )
    if not result_files:
        raise FileNotFoundError(f"No result JSON files found in {data_directory}")

    records = {}
    for result_file in result_files:
        with result_file.open(encoding="utf-8") as file:
            records[result_file.name] = json.load(file)

    task_rows, output_rows, run_rows = [], [], []
    for filename, payload in records.items():
        filename_parts = filename.removesuffix(".json").split("-")
        if filename_parts[0].isdigit():
            backend = f"{filename_parts[1]}-{filename_parts[-1].lower()}"
            family = filename_parts[-3]
            version = filename_parts[-2]
        else:
            backend = "-".join(filename_parts[:-2])
            family = filename_parts[-2]
            version = filename_parts[-1]

        for task_idx, task in enumerate(payload):
            meta = dict(
                source_file=filename,
                task_idx=task_idx,
                backend=backend,
                family=family,
                version=version,
                name=task["name"],
                problem_type=task["problem_type"],
                parallelism_model=task["parallelism_model"],
                model_reported=task.get("model"),
            )
            task_rows.append(meta)

            for output_idx, output in enumerate(task.get("outputs") or []):
                parent = dict(meta, output_idx=output_idx)
                output_fields = [
                    "did_build",
                    "are_all_valid",
                    "are_any_valid",
                    "tle",
                    "best_sequential_runtime",
                ]
                output_rows.append(
                    parent | {key: output.get(key) for key in output_fields}
                )

                for run_idx, run in enumerate(output.get("runs") or []):
                    run_rows.append(
                        parent
                        | {
                            "run_idx": run_idx,
                            **run,
                            "did_build": output.get("did_build"),
                            "best_sequential_runtime": output.get(
                                "best_sequential_runtime"
                            ),
                        }
                    )

    tasks = pd.DataFrame(task_rows)
    tasks = handle_nulls(tasks)

    outputs = pd.DataFrame(output_rows)
    outputs = handle_nulls(outputs)

    runs = pd.DataFrame(run_rows)
    runs = handle_nulls(runs)

    KEY = ["source_file", "task_idx", "output_idx"]
    assert not tasks.duplicated(["source_file", "name"]).any()
    assert not outputs.duplicated(KEY).any()
    assert not runs.duplicated(KEY + ["run_idx"]).any()
    assert "did_build" in runs.columns

    return tasks, outputs, runs
