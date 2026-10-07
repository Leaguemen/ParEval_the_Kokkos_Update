#!/usr/bin/env python3
"""Rerun complete Kokkos datasets sequentially, with separate results and logs."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
ZONE = ZoneInfo("Asia/Jakarta")


def now():
    return datetime.now(ZONE).isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def backend(value):
    choices = {"cuda": "CUDA", "serial": "Serial", "openmp": "openMP"}
    if value.lower() not in choices:
        raise argparse.ArgumentTypeError("choose CUDA, Serial, or openMP")
    return choices[value.lower()]


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", "--input_json", nargs="+", type=Path,
                        default=[ROOT / f"llm_generated_codes/kokkos-{m}-real.json"
                                 for m in ("claude", "gpt")])
    parser.add_argument("--backends", nargs="+", type=backend, default=["CUDA"])
    parser.add_argument("--driver-root", type=Path, default=ROOT / "drivers")
    parser.add_argument("--launch-configs", type=Path,
                        default=ROOT / "configs/launch_configs/launch_config_build_test.json")
    parser.add_argument("--build-configs", type=Path,
                        default=ROOT / "configs/build_configs/build_configs.json")
    parser.add_argument("--problem-sizes", type=Path,
                        default=ROOT / "configs/problem_sizes/problem_sizes.json")
    parser.add_argument("--build-timeout", type=positive, default=100)
    parser.add_argument("--run-timeout", type=positive, default=300)
    parser.add_argument("--log-interval", type=positive, default=60,
                        help="Seconds between system process snapshots (default: 60).")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results_after_running/as_json")
    parser.add_argument("--log-root", type=Path, default=ROOT / "process_logs")
    parser.add_argument("--plan", action="store_true",
                        help="Print the commands and destinations; do not create files or run code.")
    return parser.parse_args(argv)


def make_command(args, source, output, selected_backend, runner):
    return [
        sys.executable, "-u", str(runner),
        "--input_json", str(source), "--output", str(output),
        "--driver-root", str(args.driver_root.resolve()),
        "--launch-configs", str(args.launch_configs.resolve()),
        "--build-configs", str(args.build_configs.resolve()),
        "--problem-sizes", str(args.problem_sizes.resolve()),
        "--include-models", "kokkos",
        "--build-timeout", str(args.build_timeout),
        "--run-timeout", str(args.run_timeout),
        # The existing runner emits requested build/run details at DEBUG level.
        "--log", "DEBUG", "--log-build-errors", "--log-runs",
        "--hide-progress", "--yes-to-all", "--kokkos-build", selected_backend,
        # Reevaluate generated_output if the input already contains results.
        # All writes still go to the NEW output path, never the source file.
        "--overwrite",
    ]


def process_timestamp():
    """Match process_logger.sh's local `date '+%Y-%m-%d %H:%M:%S.%N'`."""
    seconds, nanoseconds = divmod(time.time_ns(), 1_000_000_000)
    local_time = datetime.fromtimestamp(seconds).strftime("%Y-%m-%d %H:%M:%S")
    return f"=== {local_time}.{nanoseconds:09d} ==="


def monitor_processes(log, stop, interval):
    """Match process_logger.sh's format while following the launched job's lifetime."""
    log.write(f"{process_timestamp()} Detected drivers/run-all.py, starting logging.\n")
    while True:
        log.write(f"{process_timestamp()}\n")
        try:
            snapshot = subprocess.run(
                ["ps", "-eo", "pid,ppid,user,%cpu,%mem,cmd", "--sort=-%cpu"],
                capture_output=True, text=True, errors="replace", timeout=5,
            )
            if snapshot.returncode:
                log.write("ps failed: " + snapshot.stderr + "\n")
            # Same as `head -30`: the header plus up to 29 system processes.
            log.writelines(snapshot.stdout.splitlines(keepends=True)[:30])
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.write(f"Process snapshot unavailable: {exc}\n")
        if stop.wait(interval):
            break
    log.write(f"{process_timestamp()} drivers/run-all.py finished, exiting.\n")


def stop_group(process):
    """Stop this job and its children on interruption, without touching other runs."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # The runner may exit before an unresponsive compiler/benchmark child does.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_job(command, console_log, process_log, interval):
    env = dict(os.environ, PYTHONUNBUFFERED="1", CMAKE_BUILD_PARALLEL_LEVEL="1",
               TZ="Asia/Jakarta")
    with console_log.open("x", buffering=1) as log, process_log.open("x", buffering=1) as processes:
        log.write(f"{now()} COMMAND {shlex.join(command)}\n")
        processes.write(f"{process_timestamp()} Waiting for drivers/run-all.py to start...\n")
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace",
                                   bufsize=1, start_new_session=True)
        stop = threading.Event()
        monitor = threading.Thread(target=monitor_processes,
                                   args=(processes, stop, interval))
        monitor.start()
        try:
            for line in process.stdout:
                log.write(line)
                # Full DEBUG output stays in the file; show useful progress live.
                if any(level in line for level in ("[INFO]", "[WARNING]", "[ERROR]")):
                    print(line, end="", flush=True)
                elif line.startswith("Executing:"):
                    print(line, end="", flush=True)
            code = process.wait()
            log.write(f"{now()} END runner_exit_code={code}\n")
            return code
        except BaseException:
            stop_group(process)
            log.write(f"{now()} INTERRUPTED runner_exit_code={process.returncode}\n")
            raise
        finally:
            process.stdout.close()
            stop.set()
            monitor.join()


def save_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)


def run_batch(args, runner=None):
    runner = Path(runner) if runner else ROOT / "drivers/run-all.py"
    configs = [args.launch_configs, args.build_configs, args.problem_sizes]
    for path in [runner, *configs, *args.input_json]:
        if not path.is_file():
            raise ValueError(f"File not found: {path}")
    launch = json.loads(args.launch_configs.read_text())
    for selected_backend in args.backends:
        if not launch.get(f"kokkos-{selected_backend}", {}).get("params"):
            raise ValueError(f"Missing launch parameters for kokkos-{selected_backend}")
    sources = []
    for path in args.input_json:
        path = path.resolve()
        records = json.loads(path.read_text())
        benchmarks = [p for p in records if p.get("parallelism_model") == "kokkos"]
        samples = sum(len(p["outputs"]) for p in benchmarks)
        if not samples:
            raise ValueError(f"No Kokkos samples in {path}")
        sources.append({"path": str(path), "sha256": sha256(path),
                        "benchmarks": len(benchmarks), "samples": samples})

    run_id = "kokkos-rerun-" + datetime.now(ZONE).strftime("%Y%m%d-%H%M%S-%f")
    output_dir = args.output_root.resolve() / run_id
    log_dir = args.log_root.resolve() / run_id
    jobs = []
    for selected_backend in args.backends:
        for source in sources:
            path = Path(source["path"])
            label = f"{len(jobs) + 1:02d}-{path.stem}-{selected_backend}"
            output = output_dir / (label + ".json")
            jobs.append({"backend": selected_backend, "input": str(path),
                         "output": str(output), "samples": source["samples"],
                         "console_log": str(log_dir / (label + ".console.log")),
                         "process_log": str(log_dir / (label + ".process.log")),
                         "command": make_command(args, path, output, selected_backend, runner),
                         "status": "pending"})
    print(f"Results: {output_dir}\nLogs:    {log_dir}", flush=True)
    for i, job in enumerate(jobs, 1):
        print(f"{i}/{len(jobs)}: {Path(job['input']).name} / {job['backend']} / "
              f"{job['samples']} samples", flush=True)
        if args.plan:
            print(shlex.join(job["command"]))
    if args.plan:
        return 0

    output_dir.mkdir(parents=True, exist_ok=False)
    if log_dir != output_dir:
        log_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"run_id": run_id, "started_at": now(), "status": "running",
                "timezone": "Asia/Jakarta", "inputs": sources, "jobs": jobs,
                "configs": {str(p.resolve()): sha256(p) for p in configs},
                "problem_sizes": str(args.problem_sizes.resolve()),
                "build_timeout": args.build_timeout, "run_timeout": args.run_timeout,
                "process_log_interval": args.log_interval, "log_dir": str(log_dir),
                "driver_sha256": {str(p.relative_to(args.driver_root)): sha256(p)
                                  for p in sorted(args.driver_root.glob("cpp/benchmarks/*/*/kokkos.cc"))}}
    manifest_path = output_dir / "manifest.json"
    save_manifest(manifest_path, manifest)
    failed = False
    try:
        for i, job in enumerate(jobs, 1):
            print(f"\n[{now()}] Starting {i}/{len(jobs)}: "
                  f"{Path(job['input']).name} ({job['backend']})", flush=True)
            job.update(status="running", started_at=now())
            save_manifest(manifest_path, manifest)
            try:
                code = run_job(job["command"], Path(job["console_log"]),
                               Path(job["process_log"]), args.log_interval)
                job.update(runner_exit_code=code,
                           status="completed" if code == 0 else "runner_failed")
                failed |= code != 0
            except OSError as exc:
                job.update(status="runner_failed", error=str(exc))
                failed = True
            job["finished_at"] = now()
            save_manifest(manifest_path, manifest)
            print(f"[{now()}] {job['status']}: {job['output']}", flush=True)
        manifest["status"] = "completed_with_runner_errors" if failed else "completed"
    except KeyboardInterrupt:
        job.update(status="interrupted", finished_at=now())
        manifest["status"] = "interrupted"
        print("\nInterrupted; completed results and logs have been kept.", flush=True)
        return 130
    finally:
        manifest["finished_at"] = now()
        save_manifest(manifest_path, manifest)
    print(f"\nBatch manifest: {manifest_path}", flush=True)
    return 1 if failed else 0


def main():
    args = get_args()
    # Apply the same cleanup as Ctrl+C when stopped by a job manager or kill.
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        return run_batch(args)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
