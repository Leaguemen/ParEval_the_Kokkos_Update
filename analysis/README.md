# Analysis

This subdirectory contains scripts for analyzing the LLM outputs and driver
results.

`dataframes.py` -- shared loading and null handling for `tasks`, `outputs`, and
`runs`. All four notebooks in `analysis/notebook` load fresh DataFrames with:

```python
from analysis.dataframes import load_dataframes

tasks, outputs, runs = load_dataframes()
```

The default dataset is
`results_after_running/as_json/kokkos-rerun-20261006-103721-542249`.
Pass another directory to `load_dataframes(path)` to change datasets.

`create-dataframe.py` -- convert results json files into CSV format

`metrics.py` -- compute pass@k, efficiency@k, speedup@k, and build@k for a 
particular results csv file

`metrics-scaling.py` -- compute metrics at different resource counts. Its
`load_kokkos_openmp_scaling` and `summarize_kokkos_openmp_scaling` functions
calculate paired strong-scaling speedup and efficiency (including maxima) from
complete valid Kokkos OpenMP thread sweeps. The older CSV command uses a
sequential-reference definition and should not be mixed with these results.

`performance_portability.py` -- compute uncapped native-relative efficiency,
three-backend harmonic portability, and portable@k for matched Kokkos samples.
Call `analyze_portability(kokkos_files, native_files, verified_sizes, llm=...)`
with Serial, OpenMP, and CUDA result paths for the same LLM. `verified_sizes`
must map **each of the six result filenames** to attested performance sizes by
problem name; the saved results do not contain these sizes. The function returns
sample metrics, per-problem metrics, and an excluded-problem audit. Use
`summarize_portability(problems)` for equal-weight means over comparable
problems. OpenMP uses 32 threads by default for both Kokkos and native runs.

`bin-the-stack.py` -- a utility script for analyzing The Stack dataset.

The arguments to each of these scripts can be found with `--help`. In general,
the workflow is to use `create-dataframe.py` to get a CSV results file for the
driver outputs and then feed this into `metrics.py` to get the relevant metrics.
This will in turn output another CSV file with the metrics divided by problem
type and execution model.
