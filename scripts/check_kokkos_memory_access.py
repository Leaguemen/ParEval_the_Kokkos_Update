#!/usr/bin/env python3
"""Inventory saved results; optionally smoke-test one original sample per affected driver.

Writes only beneath a new --output directory. Does not modify source datasets.
Timings use a reduced problem size and are not performance measurements.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drivers"))
from cpp.cpp_driver_wrapper import CppDriverWrapper


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def memory_error(output):
    return "inaccessible memory space" in (
        (output.get("run_stdout") or "") + (output.get("run_stderr") or "")
    )


def inventory():
    paths = sorted(set(
        list((ROOT / "results_after_running").rglob("*.json"))
        + list((ROOT / "unused/results_after_running").rglob("*.json"))
        + list(ROOT.glob("*results*.json"))
    ))
    datasets = []
    for path in paths:
        data = json.loads(path.read_text())
        if not isinstance(data, list):
            continue
        records = [b for b in data if isinstance(b, dict)
                   and b.get("parallelism_model") == "kokkos"]
        outputs = [o for b in records for o in b.get("outputs", [])
                   if isinstance(o, dict) and "did_build" in o]
        if not outputs:
            continue
        datasets.append({
            "path": str(path.relative_to(ROOT)), "sha256": digest(path),
            "samples": len(outputs),
            "built": sum(bool(o.get("did_build")) for o in outputs),
            "valid": sum(bool(o.get("are_all_valid")) for o in outputs),
            "memory_errors": sum(memory_error(o) for o in outputs),
            "affected_benchmarks": {
                b["name"]: sum(memory_error(o) for o in b.get("outputs", [])
                               if isinstance(o, dict))
                for b in records if any(memory_error(o) for o in b.get("outputs", [])
                                        if isinstance(o, dict))
            },
        })
    return datasets


def selected_samples():
    candidates = {}
    for model in ("claude", "gpt"):
        path = ROOT / f"results_after_running/as_json/kokkos-cuda-{model}-real2.json"
        for benchmark in json.loads(path.read_text()):
            for index, output in enumerate(benchmark["outputs"]):
                if memory_error(output):
                    candidates.setdefault(benchmark["name"], []).append(
                        (model, index, path, benchmark, output))
    selected = []
    for position, name in enumerate(sorted(candidates)):
        preferred = "claude" if position % 2 == 0 else "gpt"
        options = candidates[name]
        selected.append(next((o for o in options if o[0] == preferred), options[0]))
    return selected


def smoke(sample, backend, destination, problem_size):
    model, index, path, benchmark, original = sample
    name = benchmark["name"]
    launch = {f"kokkos-{backend}": {
        "format": "{exec_path} {args}" + (
            " --kokkos-device-id={device_id}" if backend == "CUDA" else ""),
        "params": [{"device_id": 0}] if backend == "CUDA" else [{}],
    }}
    wrapper = CppDriverWrapper(
        parallelism_model="kokkos", kokkos_build=backend, launch_configs=launch,
        problem_sizes={name: {"kokkos": str(problem_size)}},
        build_timeout=90, run_timeout=20,
    )
    record = {k: v for k, v in benchmark.items() if k != "outputs"}
    record["outputs"] = [original["generated_output"]]
    wrapper.test_all_outputs_in_prompt(record, kokkos_build=backend)
    record["verification"] = {
        "source_dataset": str(path.relative_to(ROOT)), "model": model,
        "original_output_index": index,
        "generated_output_sha256": hashlib.sha256(
            original["generated_output"].encode()).hexdigest(),
        "backend": backend, "driver_problem_size": problem_size,
        "validation_sizes": "unchanged", "performance_comparable": False,
        "original_runs": original.get("runs"),
        "driver_sha256": digest(ROOT / "drivers/cpp/benchmarks" /
                                benchmark["problem_type"] / name / "kokkos.cc"),
    }
    target = destination / f"{name}-{backend}.json"
    target.write_text(json.dumps(record, indent=2) + "\n")
    result = record["outputs"][0]
    print(name, backend, "built=", result["did_build"],
          "runs=", result["runs"], flush=True)
    return {"name": name, "backend": backend, "result_file": target.name,
            "did_build": result["did_build"], "runs": result["runs"],
            "memory_error": memory_error(result)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--backend", choices=["CUDA", "openMP"], default="CUDA")
    parser.add_argument("--only", nargs="*", help="Benchmark ID prefixes, e.g. 06 51")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--problem-size", type=int, default=64)
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    datasets = inventory()
    (destination / "inventory.json").write_text(json.dumps(datasets, indent=2) + "\n")
    for item in datasets:
        print(item["path"], "samples=", item["samples"],
              "memory_errors=", item["memory_errors"], flush=True)
    if args.run:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault("OMP_PROC_BIND", "false")
        os.chdir(ROOT / "drivers")
        samples = [s for s in selected_samples()
                   if not args.only or s[3]["name"][:2] in args.only]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            tasks = [pool.submit(smoke, s, args.backend, destination, args.problem_size)
                     for s in samples]
            results = [f.result() for f in concurrent.futures.as_completed(tasks)]
        (destination / "summary.json").write_text(
            json.dumps(sorted(results, key=lambda r: r["name"]), indent=2) + "\n")
    for item in datasets:
        assert digest(ROOT / item["path"]) == item["sha256"], item["path"]


if __name__ == "__main__":
    main()
