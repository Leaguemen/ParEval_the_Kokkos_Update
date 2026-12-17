""" Compute the metrics over the data for various resource counts.
"""
# std imports
import argparse
import json
from math import comb
from pathlib import Path
from typing import Mapping, Sequence, Union

# tpl imports
import numpy as np
import pandas as pd


# Strong-scaling functions for the Kokkos OpenMP thesis analysis. The older
# CSV functions below use a sequential reference and a different population.
DEFAULT_OPENMP_THREADS = (1, 2, 4, 8, 16, 32)


def _checked_thread_times(
    thread_times: Mapping[int, float],
    thread_counts: Sequence[int] = DEFAULT_OPENMP_THREADS,
) -> tuple[tuple[int, ...], dict[int, float]]:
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


def _sample_speedup_n(thread_times: Mapping[int, float], n: int) -> float:
    """Return one sample's T_1/T_n, using its own one-thread runtime."""
    _, times = _checked_thread_times(thread_times, tuple(sorted(thread_times)))
    if n not in times:
        raise ValueError(f"No runtime for {n} threads")
    return times[1] / times[n]


def _sample_efficiency_n(thread_times: Mapping[int, float], n: int) -> float:
    """Return one sample's T_1/(n*T_n), using its own one-thread runtime."""
    return _sample_speedup_n(thread_times, n) / n


#  Union[Sequence[float], pd.Series, np.ndarray] means the type can be Sequence[float], pd.Series np.ndarray
def speedup_n_at_k(sample_speedups: Union[Sequence[float], pd.Series, np.ndarray], k: int) -> float:
    """Return speedup_n@k: the weighted expected best of k sample speedups."""
    if k == 1:
        return speedup_n_at_1(sample_speedups)
    return _expected_best(sample_speedups, k)


def speedup_n_at_1(sample_speedups: Union[Sequence[float], pd.Series, np.ndarray]) -> float:
    """Return speedup_n@1 from all eligible samples' scores at fixed n.

    Each score is T_1/T_n for one sample; the expectation weights and sums
    those scores, with weight 1/N for every sample when k=1.
    """
    return _expected_best(sample_speedups, 1)


def efficiency_n_at_k(sample_efficiencies: Union[Sequence[float], pd.Series, np.ndarray], k: int) -> float:
    """Return efficiency_n@k: the weighted expected best of k samples."""
    if k == 1:
        return efficiency_n_at_1(sample_efficiencies)
    return _expected_best(sample_efficiencies, k)


def efficiency_n_at_1(sample_efficiencies: Union[Sequence[float], pd.Series, np.ndarray]) -> float:
    """Return efficiency_n@1 from all eligible samples' scores at fixed n."""
    return _expected_best(sample_efficiencies, 1)


def speedup_max_at_k(candidate_speedups: Union[Sequence[float], pd.Series, np.ndarray], k: int) -> float:
    """Return speedup_max@k over pooled sample-by-thread candidate scores."""
    if k == 1:
        return speedup_max_at_1(candidate_speedups)
    return _expected_best(candidate_speedups, k)


def speedup_max_at_1(candidate_speedups: Union[Sequence[float], pd.Series, np.ndarray]) -> float:
    """Return speedup_max@1 over all pooled sample-by-thread candidates."""
    return _expected_best(candidate_speedups, 1)


def efficiency_max_at_k(candidate_efficiencies: Union[Sequence[float], pd.Series, np.ndarray], k: int) -> float:
    """Return efficiency_max@k over pooled sample-by-thread candidates."""
    if k == 1:
        return efficiency_max_at_1(candidate_efficiencies)
    return _expected_best(candidate_efficiencies, k)


def efficiency_max_at_1(candidate_efficiencies: Union[Sequence[float], pd.Series, np.ndarray]) -> float:
    """Return efficiency_max@1 over all pooled sample-by-thread candidates."""
    return _expected_best(candidate_efficiencies, 1)


def load_kokkos_openmp_scaling(
    path: Union[str, Path],
    llm: str,
    thread_counts: Sequence[int] = DEFAULT_OPENMP_THREADS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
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
                **{f"runtime_{n}": times[n] for n in counts},
                **{f"sample_speedup_{n}": _sample_speedup_n(times, n) for n in counts},
                **{f"sample_efficiency_{n}": _sample_efficiency_n(times, n) for n in counts},
            })
        coverage.append({
            "LLM": llm, "source_file": path.name, "name": name,
            "problem_type": task["problem_type"],
            "samples": len(outputs), "eligible_samples": eligible,
        })
    return pd.DataFrame(samples), pd.DataFrame(coverage)


def summarize_kokkos_openmp_scaling(
    samples: pd.DataFrame,
    coverage: pd.DataFrame,
    thread_counts: Sequence[int] = DEFAULT_OPENMP_THREADS,
    k: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate the best of k eligible samples per task, then average tasks.

    For each n, the paper's combination weights apply to the per-sample
    T_1/T_n or T_1/(n*T_n) values. Unlike the paper, T_1 belongs to the same
    generated sample rather than a separate sequential reference. For max@k,
    candidates are pooled across samples and thread counts as in its Eq. (4).
    Only eligible samples enter these conditional estimates. Tasks with no
    eligible samples remain in coverage; k must fit every included task.
    """
    counts = tuple(thread_counts)
    if samples.empty:
        raise ValueError("No complete valid sweeps")
    metric_columns = [
        *[f"speedup_{n}@{k}" for n in counts], f"speedup_max@{k}",
        *[f"efficiency_{n}@{k}" for n in counts], f"efficiency_max@{k}",
    ]
    task_rows = []
    group_columns = ["LLM", "source_file", "name", "problem_type"]
    for keys, group in samples.groupby(group_columns):
    # a group is groups the 5 samples in  each problem to a single data frame
        if len(group) < k:
            raise ValueError(f"k={k} exceeds the {len(group)} eligible samples for {keys}")
        row = dict(zip(group_columns, keys))
        for n in counts:
            row[f"speedup_{n}@{k}"] = speedup_n_at_k(group[f"sample_speedup_{n}"], k)
            row[f"efficiency_{n}@{k}"] = efficiency_n_at_k(group[f"sample_efficiency_{n}"], k)
        row[f"speedup_max@{k}"] = speedup_max_at_k(
            group[[f"sample_speedup_{n}" for n in counts]].to_numpy().ravel(), k
        )
        row[f"efficiency_max@{k}"] = efficiency_max_at_k(
            group[[f"sample_efficiency_{n}" for n in counts]].to_numpy().ravel(), k
        )
        task_rows.append(row)
    task_metrics = pd.DataFrame(task_rows)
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


def _expected_best(values: Union[Sequence[float], pd.Series, np.ndarray], k: int) -> float:
    """Return the paper's expected maximum from k uniform draws without replacement.

    With N sorted candidate scores, candidate j has probability
    comb(j - 1, k - 1) / comb(N, k) of being the best selected score.
    """
    scores = np.sort(np.asarray(values, dtype=float).ravel())
    total = len(scores)
    if not isinstance(k, int) or k < 1 or k > total:
        raise ValueError(f"k must be between 1 and {total}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("candidate scores must be finite")
    denominator = comb(total, k)
    return float(sum(
        comb(j - 1, k - 1) / denominator * score
        for j, score in enumerate(scores, start=1) if j >= k
    ))


def get_args() -> argparse.Namespace:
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

def _speedupk(runtimes: Union[pd.Series, np.ndarray], baseline_runtime: float, k: int, n: int) -> pd.Series:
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

def _efficiencyk(runtimes: Union[pd.Series, np.ndarray], baseline_runtime: float, k: int, n_resources: Union[pd.Series, np.ndarray]) -> pd.Series:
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

def main() -> None:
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
