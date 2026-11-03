""" Compute the metrics over the data for various resource counts.
"""
# std imports
import argparse
import json
from math import comb
from pathlib import Path
from typing import Union

# tpl imports
import numpy as np
import pandas as pd


# Strong-scaling functions for the Kokkos OpenMP thesis analysis. The older
# CSV functions below use a sequential reference and a different population.
DEFAULT_OPENMP_THREADS = (1, 2, 4, 8, 16, 32)


def _checked_thread_times(thread_times, thread_counts=DEFAULT_OPENMP_THREADS):
    """Validate one generated sample's complete, positive runtime sweep."""
    counts = tuple(thread_counts)
    if not counts or counts[0] != 1 or len(set(counts)) != len(counts):
        raise ValueError("thread_counts must start at 1 and contain unique counts")
    if any(not isinstance(n, int) or n < 1 for n in counts):
        raise ValueError("thread counts must be positive integers")
    if set(thread_times) != set(counts):
        raise ValueError("one runtime is required for each configured thread count")
    times = {n: float(thread_times[n]) for n in counts}
    if any(not np.isfinite(value) or value <= 0 for value in times.values()):
        raise ValueError("runtimes must be finite and positive")
    return counts, times


def speedup_n_at_1(thread_times, n):
    """Paired strong-scaling speedup T_1/T_n for one generated sample."""
    _, times = _checked_thread_times(thread_times, tuple(sorted(thread_times)))
    if n not in times:
        raise ValueError(f"No runtime for {n} threads")
    return times[1] / times[n]


def efficiency_n_at_1(thread_times, n):
    """Paired strong-scaling efficiency T_1/(n*T_n)."""
    return speedup_n_at_1(thread_times, n) / n


def speedup_max_at_1(thread_times):
    """Best T_1/T_n across the configured thread counts, including n=1."""
    _, times = _checked_thread_times(thread_times, tuple(sorted(thread_times)))
    return max(times[1] / times[n] for n in times)


def efficiency_max_at_1(thread_times):
    """Best T_1/(n*T_n) over parallel configurations (n > 1)."""
    _, times = _checked_thread_times(thread_times, tuple(sorted(thread_times)))
    parallel = [n for n in times if n > 1]
    if not parallel:
        raise ValueError("efficiency_max@1 requires a parallel configuration")
    return max(times[1] / (n * times[n]) for n in parallel)


def load_kokkos_openmp_scaling(path, llm, thread_counts=DEFAULT_OPENMP_THREADS):
    """Read one result JSON and return complete valid sweeps plus coverage.

    Only samples with a successful build and exactly one valid, positive-time
    run at every configured thread count are eligible. Invalid samples remain
    in the coverage table, never in a partial scaling curve.
    """
    counts = tuple(thread_counts)
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        tasks = json.load(file)
    if not tasks:
        raise ValueError(f"No tasks in {path}")

    samples, coverage = [], []
    seen_names = set()
    for task in tasks:
        if task.get("parallelism_model") != "kokkos":
            raise ValueError(f"Non-Kokkos task in {path}: {task.get('name')}")
        name = task["name"]
        if name in seen_names:
            raise ValueError(f"Duplicate task {name} in {path}")
        seen_names.add(name)
        outputs = task.get("outputs") or []
        eligible = 0
        for output_idx, output in enumerate(outputs):
            runs = output.get("runs") or []
            by_threads = {run.get("num_threads"): run for run in runs}
            if (
                output.get("did_build") is not True
                or len(runs) != len(counts)
                or len(by_threads) != len(counts)
                or set(by_threads) != set(counts)
                or not all(
                    run.get("did_run") is True
                    and run.get("is_valid") is True
                    and run.get("exit_code") == 0
                    for run in runs
                )
            ):
                continue
            try:
                _, times = _checked_thread_times(
                    {n: run["runtime"] for n, run in by_threads.items()}, counts
                )
            except (ValueError, TypeError, KeyError):
                continue
            eligible += 1
            samples.append({
                "LLM": llm,
                "source_file": path.name,
                "name": name,
                "problem_type": task["problem_type"],
                "output_idx": output_idx,
                **{f"speedup_{n}@1": speedup_n_at_1(times, n) for n in counts},
                **{f"efficiency_{n}@1": efficiency_n_at_1(times, n) for n in counts},
                "speedup_max@1": speedup_max_at_1(times),
                "efficiency_max@1": efficiency_max_at_1(times),
            })
        coverage.append({
            "LLM": llm, "source_file": path.name, "name": name,
            "problem_type": task["problem_type"],
            "samples": len(outputs), "eligible_samples": eligible,
        })
    return pd.DataFrame(samples), pd.DataFrame(coverage)


def summarize_kokkos_openmp_scaling(samples, coverage, thread_counts=DEFAULT_OPENMP_THREADS):
    """Average eligible samples within tasks, then tasks within each LLM.

    Tasks with no complete valid sweep are absent from metric averages and
    remain visible in coverage. The two LLMs are never pooled.
    """
    counts = tuple(thread_counts)
    metric_columns = [
        *[f"speedup_{n}@1" for n in counts], "speedup_max@1",
        *[f"efficiency_{n}@1" for n in counts], "efficiency_max@1",
    ]
    if samples.empty:
        raise ValueError("No complete valid sweeps")
    task_metrics = (samples.groupby(["LLM", "source_file", "name", "problem_type"],
                                    as_index=False)[metric_columns].mean())
    task_metrics = task_metrics.merge(
        coverage, on=["LLM", "source_file", "name", "problem_type"],
        validate="one_to_one"
    )
    model_metrics = (task_metrics.groupby("LLM", as_index=False)[metric_columns].mean())
    model_coverage = coverage.groupby("LLM", as_index=False).agg(
        total_tasks=("name", "size"),
        total_samples=("samples", "sum"),
        eligible_samples=("eligible_samples", "sum"),
        eligible_tasks=("eligible_samples", lambda series: int(series.gt(0).sum())),
    )
    model_metrics = model_coverage.merge(model_metrics, on="LLM", validate="one_to_one")
    return task_metrics, model_metrics


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=str, help="Input CSV file containing the test cases.")
    parser.add_argument("-k", "--k", type=int, default=1, help="K value for speedup@k and efficiency@k")
    parser.add_argument("-n", "--n", type=int, nargs='+', default=[1,2,4,8,16,32,64,128,256,512], help="Number of resources for speedup@k and efficiency@k")
    parser.add_argument("--execution-model", choices=['mpi', 'mpi+omp', 'omp', 'kokkos'], default='mpi', help="Execution model to use for speedup@k and efficiency@k")
    parser.add_argument("-o", "--output", type=str, help="Output csv file containing the results.")
    parser.add_argument("--problem-sizes", type=str, default='../drivers/problem-sizes.json', help="Json with problem sizes. Used for calculating GPU efficiency.")
    parser.add_argument("--model-name", type=str, help="Add model name column with this value")
    return parser.parse_args()

def nCr(n: int, r: int) -> int:
    if n < r:
        return 1
    return comb(n, r)

def _speedupk(runtimes: Union[pd.Series, np.ndarray], baseline_runtime: float, k: int, n: int) -> float:
    """ Compute the speedup@k metric """
    # create a copy of the runtimes
    if isinstance(runtimes, pd.Series):
        runtimes = runtimes.values.copy()
    else:
        runtimes = runtimes.copy()

    # sort the runtimes
    runtimes.sort()

    # compute expected value
    sum = 0.0
    num_samples = runtimes.shape[0]
    for j in range(1, num_samples+1):
        num = nCr(j-1, k-1) * baseline_runtime
        den = nCr(num_samples, k) * max(runtimes[j-1], 1e-8)
        sum += num / den
    return pd.Series({f"speedup_{n}@{k}": sum})

def speedupk(df: pd.DataFrame, k: int, n: int) -> pd.DataFrame:
    """ Compute the speedup@k metric """
    df = df.copy()

    # get all runs where is_valid is true
    df = df[df["is_valid"] == True]

    # choose processor count; hardcoded right now
    df = df[df["n"] == n]
    df = df.copy()

    # use min best_sequential_runtime
    df["best_sequential_runtime"] = df.groupby(["name", "parallelism_model", "output_idx"])["best_sequential_runtime"].transform("min")

    # group by name, parallelism_model, and output_idx and call _speedupk
    df = df.groupby(["name", "parallelism_model", "problem_type"]).apply(
            lambda row: _speedupk(row["runtime"], np.min(row["best_sequential_runtime"]), k, n)
        ).reset_index()

    # compute the mean speedup@k
    df = df.groupby(["parallelism_model", "problem_type"]).agg({f"speedup_{n}@{k}": "mean"})

    return df

def _efficiencyk(runtimes: Union[pd.Series, np.ndarray], baseline_runtime: float, k: int, n_resources: Union[pd.Series, np.ndarray]) -> float:
    """ Compute the efficiency@k metric """
    # create a copy of the runtimes
    if isinstance(runtimes, pd.Series):
        runtimes = runtimes.values.copy()
    else:
        runtimes = runtimes.copy()

    if isinstance(n_resources, pd.Series):
        n_resources = n_resources.values.copy()
    else:
        n_resources = n_resources.copy()

    # sort the runtimes
    runtimes.sort()

    # make sure n_resources is all the same value and get that value
    assert np.all(n_resources == n_resources[0])
    n = int(n_resources[0])

    # compute expected value
    sum = 0.0
    num_samples = runtimes.shape[0]
    for j in range(1, num_samples+1):
        num = nCr(j-1, k-1) * baseline_runtime
        den = nCr(num_samples, k) * max(runtimes[j-1], 1e-8) * n_resources[j-1]
        sum += num / den
    return pd.Series({f"efficiency_{n}@{k}": sum})

def efficiencyk(df: pd.DataFrame, k: int, n: int) -> pd.DataFrame:
    """ Compute the efficiency@k metric """
    df = df.copy()

    # get all runs where is_valid is true
    df = df[df["is_valid"] == True]

    # choose processor count; hardcoded right now
    df = df[df["n"] == n]
    df = df.copy()

    # use min best_sequential_runtime
    df["best_sequential_runtime"] = df.groupby(["name", "parallelism_model", "output_idx"])["best_sequential_runtime"].transform("min")

    # group by name, parallelism_model, and output_idx and call _efficiencyk
    df = df.groupby(["name", "parallelism_model", "problem_type"]).apply(
            lambda row: _efficiencyk(row["runtime"], np.min(row["best_sequential_runtime"]), k, row["n"])
        ).reset_index()
    
    # compute the mean efficiency@k
    df = df.groupby(["parallelism_model", "problem_type"]).agg({f"efficiency_{n}@{k}": "mean"})

    return df

def parse_problem_size(problem_size: str) -> int:
    """ problem size is of format '(1<<n)' """
    num = problem_size.split("<<")[1][:-1]
    return 2 ** int(num)

def main():
    args = get_args()

    # read in input
    df = pd.read_csv(args.input_csv)

    # read in problem sizes
    with open(args.problem_sizes, "r") as f:
        problem_sizes = json.load(f)
        for problem in problem_sizes:
            for parallelism_model, problem_size in problem_sizes[problem].items():
                df.loc[(df["name"] == problem) & (df["parallelism_model"] == parallelism_model), "problem_size"] = parse_problem_size(problem_size)

    # remove rows where parallelism_model is kokkos and num_threads is 64
    #df = df[~((df["parallelism_model"] == "kokkos") & (df["num_threads"] == 64))]

    # filter/aggregate
    df["did_run"] = df["did_run"].fillna(False)     # if it didn't build, then this will be nan; overwrite
    df["is_valid"] = df["is_valid"].fillna(False)   # if it didn't build, then this will be nan; overwrite

    if args.execution_model == "mpi":
        df = df[df["parallelism_model"] == "mpi"]
        df["n"] = df["num_procs"]
    elif args.execution_model == "mpi+omp":
        df = df[df["parallelism_model"] == "mpi+omp"]
        df["n"] = df["num_procs"] * df["num_threads"]
    elif args.execution_model == "omp":
        df = df[df["parallelism_model"] == "omp"]
        df["n"] = df["num_threads"]
    elif args.execution_model == "kokkos":
        df = df[df["parallelism_model"] == "kokkos"]
        df["n"] = df["num_threads"]
    else:
        raise NotImplementedError(f"Unsupported execution model {args.execution_model}")

    # get values for each k
    all_results = []
    for n in args.n:
        speedup_values = speedupk(df, args.k, n)
        efficiency_values = efficiencyk(df, args.k, n)
        all_results.extend([speedup_values, efficiency_values])
    
    # merge all_results; each df has one column and the same index
    # build a new df with all the columns and the same index
    merged_df = pd.concat(all_results, axis=1).reset_index()

    # if there were no successfull builds or runs, then speedup@k will be nan after merging
    # replace NaN speedup@k values with 0.0
    for n in args.n:
        merged_df[f"speedup_{n}@{args.k}"] = merged_df[f"speedup_{n}@{args.k}"].fillna(0.0)
        merged_df[f"efficiency_{n}@{args.k}"] = merged_df[f"efficiency_{n}@{args.k}"].fillna(0.0)

    # add model name column
    if args.model_name:
        merged_df.insert(0, "model_name", args.model_name)

    # clean up column names
    column_name_map = {
        "model_name": "model",
        "parallelism_model": "execution model",
        "problem_type": "problem type",
    }
    merged_df = merged_df.rename(columns=column_name_map)

    # write to csv
    if args.output:
        merged_df.to_csv(args.output, index=False)
    else:
        pd.set_option('display.max_columns', merged_df.shape[1]+1)
        pd.set_option('display.max_rows', merged_df.shape[0]+1)
        print(merged_df)
        


if __name__ == "__main__":
    main()
