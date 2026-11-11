"""Muat hasil eksekusi ParEval dan hitung correctness per sample yang dihasilkan."""

import json
from collections.abc import Iterable, Mapping
from math import comb
from pathlib import Path
from typing import Any

import pandas as pd


def sample_succeeded(output: Mapping[str, Any]) -> bool:
    """Pastikan build berhasil dan validation sukses pada setiap run yang tercatat."""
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


def load_result_dataframe(path: str | Path, *, execution_model: str | None = None) -> pd.DataFrame:
    """Muat satu file hasil, dengan opsi memfilter prompt berdasarkan execution model.

    Setiap baris mewakili satu sample yang dihasilkan. Nested runs, source,
    logs, dan metadata prompt tetap disimpan. Build yang gagal tetap dihitung
    dalam penyebut correctness.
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


def load_result_dataframes(
    results_dir: str | Path, pattern: str = "*.json", *, execution_model: str | None = None
) -> dict[str, pd.DataFrame]:
    """Kembalikan mapping nama file ke DataFrame tanpa menggabungkan file terpisah."""
    paths = sorted(Path(results_dir).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern!r} in {results_dir}")
    return {
        path.name: load_result_dataframe(path, execution_model=execution_model)
        for path in paths
    }


def summarize_correctness(
    dataframes: Mapping[str, pd.DataFrame], *, group_by: str | Iterable[str] | None = None
) -> pd.DataFrame:
    """Hitung sample per file dan, jika diminta, per kolom seperti problem_type.

    Menerima mapping dari load_result_dataframes, termasuk DataFrame yang sudah
    difilter. Pilihan kosong menghasilkan ringkasan kosong dengan kolom tetap.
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


def pass_at_k(n: int, c: int, k: int) -> float:
    """Probabilitas setidaknya satu success dalam k pengambilan tanpa pengembalian.
    n adalah jumlah sample yang dihasilkan untuk satu problem, sedangkan c
    adalah jumlah sample yang lolos setiap run yang tercatat. Hanya
    1 <= k <= n yang didefinisikan.
    C(n-c,k) the amount of combination where all of the samples are wrong when we pick k sampels
    """
    if not (isinstance(n, int) and isinstance(c, int) and isinstance(k, int)):
        raise TypeError("n, c, and k must be integers")
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError("require 0 <= c <= n and 1 <= k <= n")
    return 1.0 - (comb(n - c, k) / comb(n, k) if n - c >= k else 0.0)


def summarize_correctness_metrics(
    dataframes: Mapping[str, pd.DataFrame], *, ks: Iterable[int] = range(1, 6)
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kembalikan compilation, success, dan pass@k per problem dan per file.

    Rate menggunakan seluruh sample yang dihasilkan sebagai penyebut. pass@k
    per file adalah rata-rata tanpa bobot dari nilai pass@k per problem. Setiap
    problem yang disertakan harus memiliki setidaknya max(ks) 
    (i.e. klo satu problem digenerate 5 sampel, semua problem harus 5 sampel juga)
    sample.
    """
    ks = tuple(ks)
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("ks must contain positive integers")

    problem_rows = []
    for filename, df in dataframes.items():
        for name, group in df.groupby("name", sort=True):
            n = len(group)
            if max(ks) > n:
                raise ValueError(f"{filename}/{name}: only {n} samples for pass@{max(ks)}")
            built = int(group["did_build"].eq(True).sum())
            correct = int(group["success"].sum())
            problem_rows.append({
                "source_file": filename,
                "name": name,
                "problem_type": group["problem_type"].iloc[0],
                "samples": n,
                "compiled": built,
                "successful": correct,
                "compilation_rate": built / n,
                "success_rate": correct / n,
                **{f"pass@{k}": pass_at_k(n, correct, k) for k in ks},
            })

    problems = pd.DataFrame(problem_rows)
    if problems.empty:
        raise ValueError("No problems found")
    rate_columns = ["compilation_rate", "success_rate", *[f"pass@{k}" for k in ks]]
    files = problems.groupby("source_file", sort=True).agg(
        problems=("name", "size"),
        samples=("samples", "sum"),
        compiled=("compiled", "sum"),
        successful=("successful", "sum"),
        **{column: (column, "mean") for column in rate_columns},
    ).reset_index()
    # Gabungkan sample untuk dua rate deskriptif; pass@k tetap rata-rata per task.
    files["compilation_rate"] = files["compiled"] / files["samples"]
    files["success_rate"] = files["successful"] / files["samples"]
    return problems, files
