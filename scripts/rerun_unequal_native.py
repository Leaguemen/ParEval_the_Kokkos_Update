#!/usr/bin/env python3
"""Rerun native samples excluded for unequal workload sizes.

The six final JSON files contain all 60 problems. Only the 24 problems listed
as unequal_workload_sizes in the saved portability exclusions are reevaluated;
the other records are copied from the existing final results.
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shlex
import signal
import sys

import rerun_kokkos as common


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "llm_generated_codes"
PRIOR = ROOT / "results_after_running/as_json"
EXCLUSIONS = ROOT / "analysis/notebook/figures/portability_exclusions.csv"
BUILD = ROOT / "configs/build_configs/build_configs.json"
LAUNCH = ROOT / "configs/launch_configs/launch_config_rerun.json"
SIZES = ROOT / "configs/problem_sizes/problem_sizes.json"
RUNNER = ROOT / "drivers/run-all.py"
MODELS = {"serial": "serial", "openmp": "omp", "cuda": "cuda"}
NAMES = [f"{backend}-{llm}-real.json"
         for backend in MODELS for llm in ("claude", "gpt")]


def args_from_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=PRIOR)
    parser.add_argument("--log-root", type=Path, default=ROOT / "process_logs")
    parser.add_argument("--build-timeout", type=common.positive, default=100)
    parser.add_argument("--run-timeout", type=common.positive, default=300)
    parser.add_argument("--log-interval", type=common.positive, default=60)
    parser.add_argument("--plan", action="store_true",
                        help="Show selected problems and commands without running.")
    return parser.parse_args(argv)


def selected_problems():
    with EXCLUSIONS.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_llm = {
        llm: {row["name"] for row in rows
              if row["LLM"] == llm and row["reason"] == "unequal_workload_sizes"}
        for llm in ("Claude", "GPT")
    }
    if not by_llm["Claude"] or by_llm["Claude"] != by_llm["GPT"]:
        raise ValueError("Unequal-workload problem sets differ or are empty; review exclusions CSV")
    sizes = json.loads(SIZES.read_text())
    names = by_llm["Claude"]
    if names - sizes.keys():
        raise ValueError("Exclusions contain problems missing from the size config")
    for name in names:
        if len({sizes[name][key] for key in ("kokkos", "serial", "omp", "cuda")}) != 1:
            raise ValueError(f"Current native and Kokkos sizes still differ: {name}")
    return names


def generated_sources(record):
    return [output if isinstance(output, str) else output["generated_output"]
            for output in record["outputs"]]


def prepare_job(name, selected, work_dir, output_dir, log_dir, args):
    source_path, prior_path = SOURCES / name, PRIOR / name
    source, prior = json.loads(source_path.read_text()), json.loads(prior_path.read_text())
    source_by_name = {record["name"]: record for record in source}
    prior_by_name = {record["name"]: record for record in prior}
    if (len(source_by_name) != len(source) or len(prior_by_name) != len(prior)
            or source_by_name.keys() != prior_by_name.keys()
            or not selected <= source_by_name.keys()):
        raise ValueError(f"Missing or duplicate problem records in {name}")
    model = MODELS[name.split("-")[0]]
    if any(record["parallelism_model"] != model for record in source):
        raise ValueError(f"Unexpected parallelism model in {name}")
    for problem in selected:
        if generated_sources(source_by_name[problem]) != generated_sources(prior_by_name[problem]):
            raise ValueError(f"Generated source mismatch: {name} / {problem}")

    subset_input = work_dir / "inputs" / name
    subset_result = work_dir / "results" / name
    command = [sys.executable, "-u", str(RUNNER), "--input_json", str(subset_input),
               "--output", str(subset_result), "--driver-root", str(ROOT / "drivers"),
               "--build-configs", str(BUILD), "--launch-configs", str(LAUNCH),
               "--problem-sizes", str(SIZES), "--include-models", model,
               "--build-timeout", str(args.build_timeout),
               "--run-timeout", str(args.run_timeout), "--log", "DEBUG",
               "--log-build-errors", "--log-runs", "--hide-progress", "--yes-to-all"]
    return {"name": name, "model": model, "source": str(source_path),
            "prior": str(prior_path), "subset_input": str(subset_input),
            "subset_result": str(subset_result), "output": str(output_dir / name),
            "console_log": str(log_dir / (name + ".console.log")),
            "process_log": str(log_dir / (name + ".process.log")),
            "source_sha256": common.sha256(source_path),
            "prior_sha256": common.sha256(prior_path),
            "command": command, "status": "pending"}


def merge_result(job, selected):
    rerun = json.loads(Path(job["subset_result"]).read_text())
    prior = json.loads(Path(job["prior"]).read_text())
    rerun_by_name = {record["name"]: record for record in rerun}
    if len(rerun_by_name) != len(rerun) or rerun_by_name.keys() != selected:
        raise ValueError(f"Incomplete rerun result: {job['name']}")
    if any(not record.get("outputs") or
           not all(isinstance(output, dict) for output in record["outputs"])
           for record in rerun):
        raise ValueError(f"Unexecuted outputs in rerun result: {job['name']}")
    merged = [rerun_by_name.get(record["name"], record) for record in prior]
    output = Path(job["output"])
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(merged, indent=4) + "\n")
    temporary.replace(output)
    job["output_sha256"] = common.sha256(output)


def main(argv=None):
    args = args_from_cli(argv)
    for path in (EXCLUSIONS, BUILD, LAUNCH, SIZES, RUNNER,
                 *(SOURCES / name for name in NAMES), *(PRIOR / name for name in NAMES)):
        if not path.is_file():
            raise FileNotFoundError(path)
    selected = selected_problems()
    run_id = "native-unequal-rerun-" + datetime.now(common.ZONE).strftime("%Y%m%d-%H%M%S-%f")
    output_dir = args.output_root.resolve() / run_id
    log_dir = args.log_root.resolve() / run_id
    work_dir = output_dir / "_work"
    jobs = [prepare_job(name, selected, work_dir, output_dir, log_dir, args)
            for name in NAMES]
    print(f"Rerunning {len(selected)} problems in each of {len(jobs)} native files.")
    print(f"Results: {output_dir}\nLogs:    {log_dir}")
    if args.plan:
        for job in jobs:
            print(shlex.join(job["command"]))
        print("Problems:", ", ".join(sorted(selected)))
        return 0

    (work_dir / "inputs").mkdir(parents=True, exist_ok=False)
    (work_dir / "results").mkdir()
    log_dir.mkdir(parents=True, exist_ok=False)
    for job in jobs:
        source = json.loads(Path(job["source"]).read_text())
        subset = [record for record in source if record["name"] in selected]
        Path(job["subset_input"]).write_text(json.dumps(subset, indent=4) + "\n")
    manifest = {"run_id": run_id, "status": "running", "started_at": common.now(),
                "timezone": "Asia/Jakarta", "selected_problems": sorted(selected),
                "selection_source": str(EXCLUSIONS), "selection_sha256": common.sha256(EXCLUSIONS),
                "configs": {str(path): common.sha256(path) for path in (BUILD, LAUNCH, SIZES)},
                "runner_sha256": common.sha256(RUNNER), "jobs": jobs}
    manifest_path = output_dir / "manifest.json"
    common.save_manifest(manifest_path, manifest)
    failed = False
    try:
        for index, job in enumerate(jobs, 1):
            print(f"[{index}/{len(jobs)}] {job['name']}", flush=True)
            job.update(status="running", started_at=common.now())
            common.save_manifest(manifest_path, manifest)
            try:
                code = common.run_job(job["command"], Path(job["console_log"]),
                                      Path(job["process_log"]), args.log_interval)
                job["runner_exit_code"] = code
                if code:
                    raise RuntimeError(f"Runner exited with code {code}")
                merge_result(job, selected)
                job["status"] = "completed"
            except (OSError, ValueError, RuntimeError) as exc:
                job.update(status="failed", error=str(exc))
                failed = True
                print(f"Failed: {exc}", file=sys.stderr, flush=True)
            job["finished_at"] = common.now()
            common.save_manifest(manifest_path, manifest)
        manifest["status"] = "completed_with_errors" if failed else "completed"
    except KeyboardInterrupt:
        job.update(status="interrupted", finished_at=common.now())
        manifest["status"] = "interrupted"
        return 130
    finally:
        manifest["finished_at"] = common.now()
        common.save_manifest(manifest_path, manifest)
    print(f"Batch manifest: {manifest_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
