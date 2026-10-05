# Repository context for thesis analysis

Reviewed on 2026-10-04 at commit `0b7a54b`. This is a working map and data audit,
not a completed thesis analysis or an exhaustive correctness audit of every
benchmark. No benchmark runs or generation requests were made during this review.

## Research scope and pipeline

The thesis concerns LLM-generated Kokkos functional correctness, performance
scalability, and performance portability. The authoritative supplied execution
data is `results_after_running/as_json/`.

1. `prompts/{kokkos,serial,openmp,cuda}-prompts.json` describe 60 problems.
2. `program_to_generate_codes/` contains API/local generation, translation,
   output cleaning, and experimental agent workflows. The OpenAI and Claude
   generators save five outputs per prompt in these experiments.
3. `llm_generated_codes/` holds eight source-generation datasets: two model
   families times Kokkos, serial C++, OpenMP, and CUDA.
4. `drivers/run-all.py` selects prompts and backends and invokes the wrappers.
5. `drivers/driver_wrapper.py` defines build/run result semantics and JSON output.
   `drivers/cpp/cpp_driver_wrapper.py` assembles source, selects backend packages,
   compiles, runs each launch configuration, and handles timeouts.
6. `drivers/cpp/benchmarks/` contains 60 directories, each with `cpu.cc`,
   `gpu.cu`, `kokkos.cc`, and `baseline.hpp`. Hooks are `init`, `compute`,
   `best`, `validate`, `reset`, and `destroy`.
7. `drivers/cpp/models/` supplies timing/validation entry points. Kokkos has
   separate Serial, OpenMP, and CUDA drivers with execution-space assertions.
8. `analysis/create-dataframe.py` flattens JSON into rows per run;
   `metrics.py` and `metrics-scaling.py` implement legacy ParEval metrics.

Other useful locations: `drivers/cpp/utilities.hpp` (validation and memory-copy
helpers), `configs/` (build, launch, size settings), `tests/` (backend selection,
specific benchmark regressions, generation postprocessing, token accounting),
`process_logs/` (process snapshots), `tpl/` (Kokkos source/build packages), and
`unused/` (archived experiments). Process logs can contain connection details;
avoid publishing them wholesale.

## Dataset inventory

All 13 result files contain 60 problems and five samples per problem (300
outputs). Categories are dense_la, fft, geometry, graph, histogram, reduce,
scan, search, sort, sparse_la, stencil, and transform: five problems each.

These are observed stored flags, not corrected estimates of LLM ability:

| Dataset stem | Built / 300 | All recorded configurations valid / 300 |
|---|---:|---:|
| serial-claude-real | 299 | 293 |
| serial-gpt-real | 297 | 290 |
| openmp-claude-real | 300 | 278 |
| openmp-gpt-real | 299 | 283 |
| cuda-claude-real | 271 | 236 |
| cuda-gpt-real | 289 | 241 |
| kokkos-serial-claude-real | 288 | 254 |
| kokkos-serial-gpt-real | 279 | 254 |
| kokkos-openmp-claude-real | 288 | 253 |
| kokkos-openmp-gpt-real | 279 | 254 |
| kokkos-cuda-claude-real | 260 | 104 |
| kokkos-cuda-claude-real2 | 260 | 104 |
| kokkos-cuda-gpt-real2 | 261 | 109 |

OpenMP and Kokkos OpenMP run each built sample at 1, 2, 4, 8, 16, and 32
threads. Other datasets have one configuration per built sample. GPU data is
single-device data, not a GPU-count scaling experiment.

Exact generated-output strings match by problem and sample index across all
three Kokkos backends, for both model families. The two Claude CUDA files also
contain the same generated programs and correctness/build outcomes; timing and
logs differ. Treat them as separate execution records of the same samples,
not extra independent generations. Which execution record to use remains a
methodological choice; do not silently pool them.

Claude records contain `model: claude-opus-5` and `reasoning_effort: medium`.
GPT records omit the precise model identifier and reasoning effort. Filenames
and defaults are insufficient proof of the actual model used. Recorded sampling
metadata also need not equal API arguments: the generator conditionally omits
sampling controls. Token counts are aggregated at prompt level.

## Result semantics

- Prompt: problem name/type, language, parallelism model, prompt text,
  generation settings, outputs, token usage, and sometimes model metadata.
- Output: generated source, source-write/build flags, source validator result,
  any/all execution and validation flags, sequential baseline, runs, compiler
  and runtime logs, and aggregate timeout flag.
- Run: `did_run`, nullable `is_valid`, nullable `runtime`, `exit_code`, and
  configuration (`num_threads` or `device_id` where applicable).
- Failed builds have `runs: null`; keep them in correctness denominators.
- Exit code zero does not imply correctness: validation failure exits zero.
- `is_source_valid` uses an empty validator for Kokkos, so it does not establish
  parallel execution or functional correctness.
- `best_sequential_runtime` is the minimum parsed sequential-reference timing
  across an output's runs. Individual baseline timings remain in concatenated
  stdout, rather than in structured run records. It is not the LLM serial time
  or the same Kokkos program's one-thread time.

Use explicit model-family, backend, source-file, experiment, problem, sample
index, and source hash fields in future normalized data. `parallelism_model`
alone is `kokkos` for all three backends and cannot distinguish them.

## Measurement and comparability

Current model drivers report seconds, averaged over five timed iterations.
The JSON retains the mean, not five independent timing observations. Reset is
outside the timed region. Validation inputs can differ from performance inputs;
`MAX_VALIDATION_ATTEMPTS` defaults to two in the shared utility header.

Kokkos CUDA uses a host timer with fences and an explicit warm-up. Native CUDA
uses CUDA events for generated computation and a host timer for its sequential
reference. Their timing scopes are not automatically interchangeable.

The current default launch file is
`configs/launch_configs/launch_config_build_test.json`; the older
`launch-configs.json` does not match the current Kokkos backend keys.

Current `problem_sizes.json` differs between Kokkos and serial on 22 problems,
OpenMP on 20, and CUDA on 23. Size parameters can represent a matrix dimension
rather than an element count. The JSON does not explicitly preserve the full
size/build configuration or source revision for each execution. Confirm the
historical settings before comparing native and Kokkos raw times.

Sample Kokkos CUDA stdout records Kokkos 5.0.0, CUDA 13.0, GNU 11.4.0,
AMPERE86, and selected NVIDIA RTX A6000 device 0. Four GPUs are listed but only
one is selected. This is evidence from that record, not verified hardware
provenance for every file. CPU model remains unconfirmed.

## Issues to account for before thesis calculations

1. **Harness failures:** Kokkos CUDA Claude has 144 aborts; GPT has 146 aborts
   and one segmentation fault. Abort logs show inaccessible-memory errors.
   In `51_stencil_edge_kernel/kokkos.cc`, `reset` directly indexes default-space
   Views from the host before generated computation, and its CUDA logs report
   inaccessible `input` memory. This establishes a harness defect for that
   case. Attribute other failures individually; do not call every abort an LLM
   error or assume all failures have the same cause.
2. **Historical fixes:** `notebooks/error_search.ipynb` and
   `CUDA_NON_LLM_ERROR_FIX_TUTORIAL.md` document benchmark issues and repairs.
   Current source is not proof that an old result used the repaired driver.
3. **Zero timing:** native CUDA Claude problem
   `32_scan_sum_of_prefix_sum_array`, zero-based sample index 3, records a valid
   run with runtime 0.0. Do not silently turn it into enormous speedup.
4. **Legacy correctness metrics:** `buildk` counts flattened run rows, which
   overweights successful builds with multiple configurations. Correctness
   aggregation requires missing-value normalization; absent validation values
   can otherwise lead to an empty count equaling an empty sum. Limit pass@k to
   k <= 5 for these five-sample datasets.
5. **Legacy performance metrics:** `metrics.py` hardcodes 32-thread selection,
   divides native OpenMP efficiency by 8 despite selecting 32 threads, and has
   speedup output disabled in `main`. Its `n` argument does not control the
   hardcoded selection. Both metric scripts use obsolete default size paths.
   The k>1 order-statistic implementation also needs review (ascending runtime
   weights and an invalid-combination helper returning 1).
6. **Selection and grouping:** legacy performance functions condition on valid
   runs and may change the population between thread counts. CSV conversion
   drops model metadata and has no explicit backend label. Naively combining
   files can merge distinct samples/backends.
7. **Definitions:** distinguish reference-relative speedup
   `T_reference/T_p` from paired strong-scaling speedup `T_1/T_p`, with
   strong-scaling efficiency `T_1/(p*T_p)`. Fixed-size thread sweeps support the
   latter; they do not establish weak scaling. GPU device_id is not a processor
   count suitable for CPU efficiency formulas.
8. **Portability:** no finished portability metric exists here. Matched Kokkos
   sources provide the pairing foundation, but platform set, reference choice,
   treatment of unsupported/incorrect cases, and workload comparability still
   need explicit definitions. Native LLM outputs are not automatically an
   optimized hardware reference.

## Follow-up implementation locations

The three files in `analysis/notebook/` were pre-existing untracked zero-byte
placeholders: correctness_analysis.ipynb, scalability_analysis.ipynb, and
performance_portability_analysis.ipynb. They were left untouched. Root notebooks
are older exploratory analyses using stale paths and settings.

For subsequent requests, build a shared loader/audit layer first when needed,
then implement the user's chosen metrics and plots. Preserve raw data and
separate observed benchmark outcomes from causal attribution. This review
adds only this context document; it does not choose the final thesis protocol.
