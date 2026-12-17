"""Read the separate TeaLeaf study without adding it to the historical 60 tasks."""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.correctness import load_result_dataframe

MODELS = ("Claude", "GPT")
BACKENDS = ("Serial", "OpenMP", "CUDA")
THREADS = (1, 2, 4, 8, 16, 32)
COLORS = {"Claude": "#d48338", "GPT": "#3b6ea8"}


def load(directory, *, include_native=False):
    """One sample row per backend evaluation and one run row per recorded launch.

    The same Kokkos sample must appear at the same index on every backend.
    Only portability needs the independently generated native baselines.
    Equal source strings at different indices remain separate draws.
    """
    samples, launches = [], []
    kinds = ("Kokkos", "Native") if include_native else ("Kokkos",)
    for model in MODELS:
        paired = None
        for backend in BACKENDS:
            target = backend.lower()
            for kind in kinds:
                kokkos = kind == "Kokkos"
                stem = f"kokkos-{model.lower()}-{target}" if kokkos else f"{target}-{model.lower()}"
                path = Path(directory) / f"tealeaf-{stem}.json"
                frame = load_result_dataframe(path)
                expected = "kokkos" if kokkos else "omp" if target == "openmp" else target
                if (not frame.name.eq("60_tealeaf_cg_calc_p").all()
                        or not frame.parallelism_model.eq(expected).all()
                        or frame.output_idx.tolist() != list(range(5))):
                    raise ValueError(f"Unexpected task, model or sample count in {path}")
                if kokkos:
                    sources = frame.generated_output.tolist()
                    if paired is not None and sources != paired:
                        raise ValueError(f"Kokkos source or order mismatch in {path}")
                    paired = sources

                for output in frame.itertuples():
                    key = dict(model=model, kind=kind, backend=backend, sample=output.output_idx + 1)
                    runs = output.runs or []
                    threads = sorted(r.get("num_threads", 1) for r in runs)
                    complete = threads == (list(THREADS) if backend == "OpenMP" else [1])
                    built = bool(output.did_build)
                    kernel = built and complete and all(r["kernel_passed"] for r in runs)
                    solver = built and complete and all(r["application_passed"] for r in runs)
                    passed = bool(output.success and output.is_source_valid and kernel and solver)
                    samples.append(dict(**key, source=output.generated_output, built=built,
                                        kernel=kernel, solver=solver, passed=passed))
                    for run in runs:
                        if run["backend"] != target:
                            raise ValueError(f"Unexpected backend in {path}")
                        elapsed = run.get("runtime")
                        valid = (built and output.is_source_valid and run["did_run"]
                                 and run["exit_code"] == 0 and run["is_valid"]
                                 and run["kernel_passed"] and run["application_passed"]
                                 and elapsed is not None and np.isfinite(elapsed) and elapsed > 0)
                        launches.append(dict(
                            **key, threads=run.get("num_threads", 1), valid=bool(valid),
                            seconds=elapsed, original=run.get(f"original_{kind.lower()}_runtime"),
                            control=run.get("original_actual"), candidate=run.get("candidate_actual")))
    return pd.DataFrame(samples), pd.DataFrame(launches)
