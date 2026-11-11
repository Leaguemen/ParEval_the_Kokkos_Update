"""Performance portability of matched Kokkos samples across three backends.

The analysis requires verified performance workload sizes for *each* result
file. Result JSON does not store the size used to compile each benchmark, so a
current configuration file alone is not evidence of a historical run's size.
Pass ``verified_sizes`` as ``{filename: {problem_name: size}}``, where each
entry has been checked against that result file's execution provenance. Sizes
may be positive integers or strings such as ``(1<<20)``. Problems with absent
or unequal sizes are excluded, not assigned zero portability.

For an included problem, a native baseline is the median positive runtime of
the same LLM's valid native samples on that backend. Native and Kokkos OpenMP
use the same fixed thread count (default: 32) because it is the highest recorded count shared by native and Kokkos OpenMP;
the other backends use their single configured run. A Kokkos sample's backend efficiency is baseline/time,
without a cap at one. Its harmonic portability is zero if any backend has no
valid Kokkos run; otherwise it is |H| / sum(1 / efficiency). portable@k counts
samples with positive portability, using the usual without-replacement
estimator per problem. No failing or missing sample is dropped from its n.
"""

from __future__ import annotations

import json
from math import comb, isfinite
from pathlib import Path
import re
from statistics import median
from typing import Mapping

import pandas as pd


BACKENDS = ("serial", "openmp", "cuda")
_SHIFT_SIZE = re.compile(r"\(?\s*1\s*<<\s*(\d+)\s*\)?\Z")


def parse_workload_size(value: int | str) -> int:
    """Normalize an attested positive workload size without evaluating code."""
    if isinstance(value, bool):
        raise ValueError("workload size must be a positive integer")
    if isinstance(value, int):
        size = value
    elif isinstance(value, str):
        text = value.strip()
        match = _SHIFT_SIZE.fullmatch(text)
        size = 1 << int(match.group(1)) if match else int(text)
    else:
        raise ValueError("workload size must be a positive integer")
    if size <= 0:
        raise ValueError("workload size must be positive")
    return size


def backend_efficiency(native_baseline: float, kokkos_runtime: float) -> float:
    """Ratio of native median time to one Kokkos sample's time (uncapped)."""
    baseline, runtime = float(native_baseline), float(kokkos_runtime)
    if not all(isfinite(value) and value > 0 for value in (baseline, runtime)):
        raise ValueError("baseline and runtime must be finite and positive")
    return baseline / runtime


def harmonic_portability(efficiencies: Mapping[str, float | None],
                         backends=BACKENDS) -> float:
    """Return phi; a missing or invalid Kokkos backend has phi = 0."""
    backends = tuple(backends)
    if not backends or len(set(backends)) != len(backends):
        raise ValueError("backends must be nonempty and unique")
    if any(backend not in efficiencies for backend in backends):
        return 0.0
    try:
        values = [float(efficiencies[backend]) for backend in backends]
    except (TypeError, ValueError):
        return 0.0
    if any(not isfinite(value) or value <= 0 for value in values):
        return 0.0
    return len(backends) / sum(1 / value for value in values)


def portable_at_k(n: int, c: int, k: int) -> float:
    """Probability that k draws from n samples include a portable sample."""
    if any(isinstance(value, bool) or not isinstance(value, int)
           for value in (n, c, k)):
        raise TypeError("n, c, and k must be integers")
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("require 0 <= c <= n and 1 <= k <= n")
    return 1 - (comb(n - c, k) / comb(n, k) if n - c >= k else 0.0)


def _load_tasks(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as file:
        records = json.load(file)
    tasks = {task["name"]: task for task in records}
    if len(tasks) != len(records) or not tasks:
        raise ValueError(f"Duplicate or absent tasks in {path}")
    return tasks


def _valid_runtime(output: dict, backend: str, openmp_threads: int) -> float | None:
    if output.get("did_build") is not True:
        return None
    runs = output.get("runs") or []
    if backend == "openmp":
        selected = [run for run in runs if run.get("num_threads") == openmp_threads]
    else:
        selected = runs
    if len(selected) != 1:
        return None
    run = selected[0]
    if (run.get("did_run") is not True or run.get("is_valid") is not True
            or run.get("exit_code") != 0):
        return None
    try:
        runtime = float(run["runtime"])
    except (KeyError, TypeError, ValueError):
        return None
    return runtime if isfinite(runtime) and runtime > 0 else None


def _workload_status(problem: str, files: Mapping[str, Mapping[str, Path]],
                     verified_sizes: Mapping[str, Mapping[str, int | str]]) -> str | None:
    """Return an exclusion reason, or None for fully verified equal sizes."""
    sizes = []
    for kind in ("kokkos", "native"):
        for backend in BACKENDS:
            filename = files[kind][backend].name
            value = verified_sizes.get(filename, {}).get(problem)
            if value is None:
                return f"unverified_workload:{filename}"
            try:
                sizes.append(parse_workload_size(value))
            except (ValueError, TypeError):
                return f"invalid_workload_size:{filename}"
    if len(set(sizes)) != 1:
        return "unequal_workload_sizes"
    return None


def analyze_portability(
    kokkos_files: Mapping[str, str | Path],
    native_files: Mapping[str, str | Path],
    verified_sizes: Mapping[str, Mapping[str, int | str]],
    *,
    llm: str,
    openmp_threads: int = 32,
    ks=(1, 2, 3, 4, 5),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (sample metrics, problem metrics, excluded problems).

    Both file mappings use the keys ``serial``, ``openmp``, and ``cuda``.
    ``verified_sizes`` is keyed by each input file's basename; every included
    problem needs six attested, equal sizes. A problem without a valid native
    baseline on any backend is excluded because its efficiency is undefined.
    Kokkos outputs are paired by problem name and sample index, with generated
    source equality checked across all three backends.
    """
    if not isinstance(openmp_threads, int) or openmp_threads < 1:
        raise ValueError("openmp_threads must be a positive integer")
    ks = tuple(ks)
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("ks must contain positive integers")
    files = {"kokkos": kokkos_files, "native": native_files}
    if any(set(files[kind]) != set(BACKENDS) for kind in files):
        raise ValueError("each file mapping must contain serial, openmp, cuda")
    files = {kind: {backend: Path(path) for backend, path in mapping.items()}
             for kind, mapping in files.items()}
    names = [path.name for mapping in files.values() for path in mapping.values()]
    if len(set(names)) != len(names):
        raise ValueError("result filenames must be unique")
    datasets = {kind: {backend: _load_tasks(path) for backend, path in mapping.items()}
                for kind, mapping in files.items()}
    problem_names = set(datasets["kokkos"]["serial"])
    if any(set(tasks) != problem_names for group in datasets.values()
           for tasks in group.values()):
        raise ValueError("the six result files must contain the same problems")

    sample_rows, problem_rows, excluded_rows = [], [], []
    for problem in sorted(problem_names):
        reason = _workload_status(problem, files, verified_sizes)
        if reason:
            excluded_rows.append({"LLM": llm, "name": problem, "reason": reason})
            continue
        native_baselines = {}
        for backend in BACKENDS:
            task = datasets["native"][backend][problem]
            runtimes = [runtime for output in task.get("outputs") or []
                        if (runtime := _valid_runtime(output, backend, openmp_threads))
                        is not None]
            if not runtimes:
                reason = f"no_valid_native_baseline:{backend}"
                break
            native_baselines[backend] = median(runtimes)
        if reason:
            excluded_rows.append({"LLM": llm, "name": problem, "reason": reason})
            continue

        kokkos_tasks = {backend: datasets["kokkos"][backend][problem]
                        for backend in BACKENDS}
        outputs = {backend: kokkos_tasks[backend].get("outputs") or []
                   for backend in BACKENDS}
        counts = {len(items) for items in outputs.values()}
        if len(counts) != 1 or not counts.pop():
            raise ValueError(f"Unequal or empty Kokkos sample sets for {problem}")
        n = len(outputs["serial"])
        if max(ks) > n:
            raise ValueError(f"{problem}: only {n} samples for portable@{max(ks)}")
        portable_count = 0
        phis = []
        for index in range(n):
            sources = [outputs[backend][index].get("generated_output")
                       for backend in BACKENDS]
            if (any(not isinstance(source, str) for source in sources)
                    or len(set(sources)) != 1):
                raise ValueError(f"Kokkos source mismatch for {problem} sample {index}")
            runtimes = {backend: _valid_runtime(outputs[backend][index], backend,
                                                openmp_threads)
                        for backend in BACKENDS}
            efficiencies = {
                backend: (backend_efficiency(native_baselines[backend], runtime)
                          if runtime is not None else None)
                for backend, runtime in runtimes.items()
            }
            phi = harmonic_portability(efficiencies)
            portable_count += phi > 0
            phis.append(phi)
            sample_rows.append({
                "LLM": llm, "name": problem,
                "problem_type": kokkos_tasks["serial"]["problem_type"],
                "output_idx": index, "openmp_threads": openmp_threads,
                **{f"baseline_{backend}": native_baselines[backend]
                   for backend in BACKENDS},
                **{f"runtime_{backend}": runtimes[backend] for backend in BACKENDS},
                **{f"efficiency_{backend}": efficiencies[backend]
                   for backend in BACKENDS},
                "phi": phi, "portable": phi > 0,
            })
        problem_rows.append({
            "LLM": llm, "name": problem,
            "problem_type": kokkos_tasks["serial"]["problem_type"],
            "samples": n, "portable_samples": portable_count,
            "mean_phi": sum(phis) / n,
            **{f"portable@{k}": portable_at_k(n, portable_count, k) for k in ks},
        })
    return (pd.DataFrame(sample_rows), pd.DataFrame(problem_rows),
            pd.DataFrame(excluded_rows, columns=["LLM", "name", "reason"]))


def summarize_portability(problems: pd.DataFrame) -> pd.DataFrame:
    """Macro-average phi and portable@k over included problems, by LLM."""
    if problems.empty:
        raise ValueError("No comparable problems to summarize")
    metrics = [column for column in problems if column == "mean_phi"
               or column.startswith("portable@")]
    summary = problems.groupby("LLM", as_index=False)[metrics].mean()
    counts = problems.groupby("LLM", as_index=False).agg(
        comparable_problems=("name", "size"),
        generated_samples=("samples", "sum"),
        portable_samples=("portable_samples", "sum"),
    )
    return counts.merge(summary, on="LLM", validate="one_to_one")
