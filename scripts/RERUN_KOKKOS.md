**Sequential full Kokkos reruns**

From the repository root, run:

```bash
python3 scripts/rerun_kokkos.py
```

The default evaluates all **300 Claude samples, then all 300 GPT samples, on CUDA**. The inputs are `llm_generated_codes/kokkos-claude-real.json` and `llm_generated_codes/kokkos-gpt-real.json`; their prompts and implementations match the archived CUDA `real2` datasets. Samples, launch configurations, datasets, and backends are processed one at a time. “Sequential” describes evaluation scheduling; each generated implementation still uses its selected Kokkos backend.

To run all three backends in order:

```bash
python3 scripts/rerun_kokkos.py --backends Serial openMP CUDA
```

This runs Serial Claude → Serial GPT → OpenMP Claude → OpenMP GPT → CUDA Claude → CUDA GPT. OpenMP follows the configured thread counts sequentially. The existing backend installations and compiler environment used by `drivers/run-all.py` are required.

To preview the exact commands without starting evaluations or creating files:

```bash
python3 scripts/rerun_kokkos.py --backends Serial openMP CUDA --plan
```

To select your own input file, including a small build-test dataset:

```bash
python3 scripts/rerun_kokkos.py --input-json /path/to/codes_build_test_gpt.json
```

You can supply multiple input files after `--input-json`; their order is preserved. A previous results JSON is also accepted: the wrapper passes `--overwrite` to reevaluate its `generated_output` entries, while writing exclusively to a **new destination**. This flag does not overwrite the input file.

**Settings matched to the reference command**

| Setting | Default |
|---|---|
| Driver | `drivers/run-all.py` with `--driver-root drivers` |
| Selected model | `--include-models kokkos` |
| Backend | CUDA |
| Launch configuration | `configs/launch_configs/launch_config_build_test.json` |
| Build configuration | `configs/build_configs/build_configs.json` |
| Problem sizes | `configs/problem_sizes/problem_sizes.json` — production sizes |
| Build timeout | 100 seconds per compiler/configuration command |
| Run timeout | 300 seconds per executable launch |
| Sample limit | None |
| Early exit after failed sample/configuration | Disabled |
| CMake build concurrency | One build worker |
| Process-log interval | 60 seconds |

The wrapper uses the same Python interpreter with which you launch it. Backend selection also respects the existing `PAREVAL_KOKKOS_SERIAL_ROOT`, `PAREVAL_KOKKOS_OPENMP_ROOT`, and `PAREVAL_KOKKOS_CUDA_ROOT` environment variables through the normal runner.

**Results and process logs**

Each invocation prints its new directories. Their shared ID is timestamped in Asia/Jakarta, with microseconds to avoid collisions:

```text
results_after_running/as_json/kokkos-rerun-<timestamp>/
    manifest.json
    01-kokkos-claude-real-CUDA.json
    02-kokkos-gpt-real-CUDA.json

process_logs/kokkos-rerun-<timestamp>/
    01-kokkos-claude-real-CUDA.console.log
    01-kokkos-claude-real-CUDA.process.log
    02-kokkos-gpt-real-CUDA.console.log
    02-kokkos-gpt-real-CUDA.process.log
```

The console log captures combined stdout and stderr, including compiler errors and executable diagnostics. The runner emits those details at `DEBUG` even when `--log-build-errors` is supplied, so the wrapper requests `DEBUG` and shows only concise progress in your terminal. Full diagnostics are also retained in the result JSON by the existing runner.

The process log matches the format of `scripts/process_logger.sh` and the existing logs in `process_logs/`: `=== YYYY-MM-DD HH:MM:SS.nnnnnnnnn ===` timestamp markers, followed by the first 30 lines of `ps -eo pid,ppid,user,%cpu,%mem,cmd --sort=-%cpu`. Each snapshot contains the header and up to 29 system processes, ordered by CPU use, with the columns `PID PPID USER %CPU %MEM CMD`. It includes the same waiting, detected, and finished messages. Process timestamps use the machine's local timezone (or the launch environment's `TZ`), just like the shell logger. Logging stops when the specific launched job finishes. The default interval is 60 seconds.

```text
=== 2026-10-05 18:00:00.123456789 === Waiting for drivers/run-all.py to start...
=== 2026-10-05 18:00:00.124456789 === Detected drivers/run-all.py, starting logging.
=== 2026-10-05 18:00:00.125456789 ===
    PID    PPID USER     %CPU %MEM CMD
  12345   12300 sean     99.0  0.1 /tmp/benchmark/a.out
```

This format applies to newly launched batches; existing log files are preserved.

The manifest records commands, input/configuration hashes, benchmark-driver hashes, result/log paths, job statuses, start/end times, and runner exit codes. `completed` means the evaluation runner exited normally; generated samples may still have compilation failures, crashes, or failed validation. Inspect the result JSON for sample correctness. A nonzero runner exit is recorded, later jobs are attempted, and the wrapper exits nonzero after the batch.

To watch a log while the script runs:

```bash
tail -f process_logs/kokkos-rerun-<timestamp>/01-kokkos-claude-real-CUDA.console.log
```

To change timeouts or logging frequency:

```bash
python3 scripts/rerun_kokkos.py \
  --build-timeout 100 --run-timeout 300 --log-interval 30
```

Other options include `--launch-configs`, `--build-configs`, `--problem-sizes`, `--output-root`, and `--log-root`. Run `python3 scripts/rerun_kokkos.py --help` for the complete list.

Ctrl+C or SIGTERM stops the active runner and its child process group, records the interruption, and preserves completed outputs and logs. The underlying runner checkpoints after each benchmark; an interrupted benchmark may not yet be saved. Running this wrapper again starts a new batch; automatic resume is not implemented.
