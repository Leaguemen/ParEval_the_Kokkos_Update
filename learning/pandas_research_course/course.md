---
title: "Pandas for Your Research Data"
subtitle: "A practical crash course using ParEval and Kokkos results"
author: "Theory • Practice • Worked solutions"
date: "6 October 2026"
geometry: margin=23mm
fontsize: 10pt
colorlinks: true
linkcolor: teal
urlcolor: teal
toc: true
toc-depth: 1
header-includes:
  - \usepackage{fvextra}
  - \DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,commandchars=\\\{\},fontsize=\small}
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \fancyhead[L]{\small Pandas for research}
  - \fancyhead[R]{\small ParEval / Kokkos}
  - \setlength{\headheight}{14pt}
---

\newpage

# How to use this course

This is a practical introduction to pandas for your ParEval/Kokkos research. It assumes basic Python variables, lists, dictionaries, loops, and functions; no previous pandas experience is required. Allow about 6–8 hours, or split it into four sessions: ingestion (1–3), cleaning and summaries (4–6), comparisons and figures (7–10), and uncertainty and reporting (11–13).

Every lesson has **theory**, a **practice task**, a **worked solution**, and **actual output from your files**. Read the theory, try the exercise in the practice notebook, and only then consult the solution. Run lessons in order: later cells use earlier variables. The setup and ingestion cells are supplied in both notebooks so that you can focus on analysis. If you get stuck, copy that lesson's solution into your practice notebook before continuing.

The source folder is `results_after_running/as_json`, not the singular `result_after_running/as_json` in the request. Raw files are never modified. All numbers in this edition come from the local snapshot inspected on 6 October 2026. File labels such as `gpt`, `claude`, `real`, and `real2` are provenance labels, not verified model identities or independent experimental replicates.

## Your notebook toolkit

| Tool | What you use it for here |
|:--|:--|
| Jupyter | Run small code cells; keep explanations beside outputs |
| pathlib + json | Locate files and load their nested Python objects |
| pandas | Tables, filtering, missing data, grouping, reshaping, joins |
| NumPy | Array arithmetic, finite-value checks, logarithms, resampling |
| Matplotlib | Explicit axes, scaling curves, distribution plots, export |
| seaborn (optional) | Convenient statistical and category plots |
| SciPy (optional) | Statistical estimators and bootstrap intervals |
| hashlib | Record which exact source files were analyzed |

The executable core requires only pandas, NumPy, and Matplotlib. Optional seaborn and SciPy examples are clearly marked. Their absence does not prevent completing the course.

## Jupyter habits that prevent research mistakes

From the repository root, use the existing Python environment if it has the packages. If Jupyter is missing, install it in the environment you intend to use:

```bash
venv/bin/python -m pip install jupyterlab ipykernel
venv/bin/python -m ipykernel install --user \
  --name pareval --display-name "Python (ParEval)"
venv/bin/python -m jupyterlab
```

Open `learning/pandas_research_course/practice.ipynb` and select that kernel. Shift+Enter executes a cell. `df.head()` as the last expression displays a table; `print(df.head())` gives plain text. `help(pd.merge)` shows documentation. `%timeit expression` measures Python analysis speed, not the C++ benchmark runtime recorded in your JSON.

A kernel keeps variables even when cells are rearranged or deleted. Before trusting results, restart the kernel and run all cells from the top. Save the notebook with outputs and the package versions. A missing-file error usually means the working directory is wrong; the setup below searches parent directories automatically.

## Understand the observational units

Your JSON has three levels: a benchmark record contains generated **outputs**, and each output contains **runs** at particular configurations. An output index identifies a generated candidate within one file and task. A run index identifies one recorded configuration within that candidate. Neither is automatically an independent timing repetition.

We build three tables: `tasks` (file × benchmark record), `outputs` (file × record × candidate), and `runs` (file × record × candidate × run). Use the output table to calculate build rates, including outputs with no runs. Use the run table for runtime analysis. Joining task metadata onto runs repeats that metadata; it does not create new independent tasks.

The repository's drivers print time in seconds and generally average over `NITER`. These JSON files contain aggregate runtime values, not the underlying individual timing samples. Do not infer timing variance from those missing samples.

\newpage

# 1. Setup, files, and reproducibility

## Theory

A DataFrame is a two-dimensional labeled table; a Series is a single labeled column. Python lists and dictionaries describe the nested input; pandas gives you operations over whole columns. Before calculating anything, discover the files and record provenance. A content hash detects identical bytes; a canonical JSON hash also ignores object-key order and whitespace. Neither establishes whether two different files are scientifically independent.

## Practice

Locate every JSON file, report the number of benchmark records per file, and detect exact semantic duplicates. Why would silently concatenating duplicate experiments distort a summary?

## Worked solution

```python
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "results_after_running/as_json").is_dir())
DATA = ROOT / "results_after_running/as_json"
ART = ROOT / "learning/pandas_research_course/exports"
ART.mkdir(parents=True, exist_ok=True)
files = sorted(DATA.glob("*.json"))
records, manifest_rows = {}, []
for path in files:
    payload = json.loads(path.read_text())
    records[path.name] = payload
    canonical = json.dumps(payload, sort_keys=True)
    manifest_rows.append({
        "file": path.name, "tasks": len(payload),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "json_hash": hashlib.sha256(canonical.encode()).hexdigest()
    })
manifest = pd.DataFrame(manifest_rows)
print("Python", sys.version.split()[0])
print("pandas", pd.__version__, "NumPy", np.__version__)
print("Files:", len(files))
print(manifest[["file", "tasks"]].to_string(index=False))
duplicates = manifest.duplicated("json_hash", keep=False)
print("Semantic duplicate files:")
print(manifest.loc[duplicates, "file"].to_string(index=False))
```

**Actual output**

```text
Python 3.12.3
pandas 3.0.5 NumPy 2.5.1
Files: 13
                          file  tasks
         cuda-claude-real.json     60
            cuda-gpt-real.json     60
  kokkos-cuda-claude-real.json     60
 kokkos-cuda-claude-real2.json     60
    kokkos-cuda-gpt-real2.json     60
kokkos-openmp-claude-real.json     60
   kokkos-openmp-gpt-real.json     60
kokkos-serial-claude-real.json     60
   kokkos-serial-gpt-real.json     60
       openmp-claude-real.json     60
          openmp-gpt-real.json     60
       serial-claude-real.json     60
          serial-gpt-real.json     60
Semantic duplicate files:
Series([], )
```

**Interpretation**

Keep all source files during the audit. In this course the analysis explicitly selects filenames ending in `-real.json`; `real2` remains visible in the audit. This is a teaching scope choice, not evidence that `real` is the authoritative version. It excludes the GPT Kokkos-CUDA file, which exists here only as `real2`. For a publication, establish which run version to use from experiment records, then rerun the notebook.

\newpage

# 2. Flatten the nested JSON without losing failures

## Theory

Normalization gives each table one meaning per row. A generated output can have `runs: null`; treating it as an empty list preserves the output while emitting zero run rows. Do not overwrite parent fields with similarly named child fields. Here we select explicit columns and attach parent IDs. `pd.json_normalize` is helpful for dictionaries, but a deeply nested record path needs missing lists cleaned first. Loops are appropriate for parsing nested records; subsequent analysis should use column operations.

## Practice

Create the three tables. Keep filename, benchmark identity, candidate index, and run index. Preserve output-level failures even when no runs exist. Extract the backend and model-family labels from filenames, because `parallelism_model == "kokkos"` alone cannot distinguish Kokkos backends.

## Worked solution

```python
task_rows, output_rows, run_rows = [], [], []
for filename, payload in records.items():
    stem, version = filename.removesuffix(".json").rsplit("-", 1)
    backend, family = stem.rsplit("-", 1)
    for task_idx, task in enumerate(payload):
        meta = dict(source_file=filename, task_idx=task_idx,
                    backend=backend, family=family, version=version,
                    name=task["name"],
                    problem_type=task["problem_type"],
                    parallelism_model=task["parallelism_model"],
                    model_reported=task.get("model"))
        task_rows.append(meta)
        for output_idx, output in enumerate(task.get("outputs") or []):
            parent = dict(meta, output_idx=output_idx)
            fields = ["did_build", "are_all_valid", "are_any_valid",
                      "tle", "best_sequential_runtime"]
            output_rows.append(parent | {
                key: output.get(key) for key in fields})
            for run_idx, run in enumerate(output.get("runs") or []):
                run_rows.append(parent | {
                    "run_idx": run_idx, **run,
                    "best_sequential_runtime":
                        output.get("best_sequential_runtime")})
tasks = pd.DataFrame(task_rows)
outputs = pd.DataFrame(output_rows)
runs = pd.DataFrame(run_rows)
KEY = ["source_file", "task_idx", "output_idx"]
assert not outputs.duplicated(KEY).any()
assert not runs.duplicated(KEY + ["run_idx"]).any()
assert not tasks.duplicated(["source_file", "name"]).any()
print("Rows:", len(tasks), len(outputs), len(runs))
print("Unique benchmarks:", tasks["name"].nunique())
print("Categories:", sorted(tasks["problem_type"].unique()))
print("Example run columns:", runs.columns.tolist())
```

**Actual output**

```text
Rows: 780 3900 9500
Unique benchmarks: 60
Categories: ['dense_la', 'fft', 'geometry', 'graph', 'histogram', 'reduce', 'scan', 'search', 'sort', 'sparse_la', 'stencil', 'transform']
Example run columns: ['source_file', 'task_idx', 'backend', 'family', 'version', 'name', 'problem_type', 'parallelism_model', 'model_reported', 'output_idx', 'run_idx', 'did_run', 'is_valid', 'runtime', 'exit_code', 'best_sequential_runtime', 'device_id', 'num_threads']
```

**Interpretation**

`task_idx` is a local structural ID; `name` is the semantic benchmark label we use when matching systems. The assertions expose assumptions rather than silently dropping rows. `dict_a | dict_b` combines dictionaries in Python 3.9+; the right side wins when keys overlap. A DataFrame built from dictionaries fills absent keys with missing values.

\newpage

# 3. Inspect, select, and ask small questions

## Theory

Use `shape` for row/column counts, `info()` for types and missingness, `head()` for examples, and `describe()` for numerical summaries. `df["runtime"]` returns a Series; `df[["runtime"]]` returns a DataFrame. `.loc[rows, columns]` selects by labels or a boolean mask; `.iloc` selects by integer position. Combine masks with `&` and `|`, wrapping each comparison in parentheses. Python `and` does not combine pandas Series.

## Practice

Inspect run types. Select the first five valid, one-thread OpenMP GPT records, showing task name, output index, and runtime. Count benchmark categories once per task, not once per run. Explain why counting categories in the run table overweights threaded backends.

## Worked solution

```python
print(runs[["runtime", "num_threads", "is_valid"]].dtypes)
mask = ((runs["backend"] == "openmp") &
        (runs["family"] == "gpt") &
        (runs["num_threads"] == 1) &
        runs["is_valid"].eq(True))
print(runs.loc[mask, ["name", "output_idx", "runtime"]]
      .head().to_string(index=False))
unique_tasks = tasks.drop_duplicates("name")
print(unique_tasks["problem_type"].value_counts().to_string())
```

**Actual output**

```text
runtime        float64
num_threads    float64
is_valid        object
dtype: object
                       name  output_idx  runtime
13_geometry_closest_pair_2d           0 0.069003
13_geometry_closest_pair_2d           1 0.069097
13_geometry_closest_pair_2d           2 0.066420
13_geometry_closest_pair_2d           3 0.069358
13_geometry_closest_pair_2d           4 0.069327
problem_type
geometry     5
transform    5
reduce       5
dense_la     5
sort         5
sparse_la    5
stencil      5
histogram    5
search       5
fft          5
scan         5
graph        5
```

**Interpretation**

A benchmark with six thread settings contributes six run rows for each candidate, whereas a serial or GPU candidate often contributes one. Row counts are not task counts. `drop_duplicates("name")` is appropriate only for this category inventory because the category is a task attribute; it is not a general recipe for deduplicating experiments.

\newpage

# 4. Types, missingness, and an explicit validity policy

## Theory

Missing, false, and zero are different. A missing build flag is unknown; a false flag reports failure. A missing thread count is expected on a GPU run and must not automatically become one. For timing summaries require `did_run`, `is_valid`, a finite runtime, and runtime > 0. For speedup additionally require a finite positive baseline. `pd.to_numeric(errors="coerce")` converts unparseable values to missing; audit how often that happens. Use `.copy()` when creating a table you intend to modify.

## Practice

Convert timing columns to numbers and flags to nullable booleans. Count missing values and non-finite or non-positive runtimes. Create separate eligibility flags for timing and speedup. Keep failures in the raw tables. Restrict the teaching analysis to `real` files.

## Worked solution

```python
for col in ["runtime", "best_sequential_runtime", "num_threads"]:
    runs[col] = pd.to_numeric(runs[col], errors="coerce")
for col in ["did_run", "is_valid"]:
    runs[col] = runs[col].astype("boolean")
for col in ["did_build", "are_all_valid", "are_any_valid", "tle"]:
    outputs[col] = outputs[col].astype("boolean")
valid_time = np.isfinite(runs["runtime"]) & runs["runtime"].gt(0)
valid_base = (np.isfinite(runs["best_sequential_runtime"]) &
              runs["best_sequential_runtime"].gt(0))
runs["timing_ok"] = (runs["did_run"].fillna(False) &
                     runs["is_valid"].fillna(False) & valid_time)
runs["speedup_ok"] = runs["timing_ok"] & valid_base
print(runs[["runtime", "num_threads", "is_valid"]]
      .isna().sum().to_string())
print("Non-finite/non-positive runtime:", int((~valid_time).sum()))
print("All-file timing eligible:", int(runs["timing_ok"].sum()))
O = outputs.loc[outputs["version"].eq("real")].copy()
R = runs.loc[runs["version"].eq("real")].copy()
T = R.loc[R["timing_ok"]].copy()
V = R.loc[R["speedup_ok"]].copy()
print("Selected outputs/runs/timings/speedups:",
      len(O), len(R), len(T), len(V))
```

**Actual output**

```text
runtime        1116
num_threads    2504
is_valid        761
Non-finite/non-positive runtime: 1117
All-file timing eligible: 8383
Selected outputs/runs/timings/speedups: 3300 8979 8170 8170
```

**Interpretation**

Do not replace invalid runtimes with zero: zero would make failed programs appear fastest and create division by zero. Do not use blanket `dropna()`: GPU records legitimately lack `num_threads`. `fillna(False)` above defines eligibility as requiring explicit success; it does not rewrite the original nullable flags.

\newpage

# 5. Groupby: reliability with honest denominators

## Theory

Groupby follows split, calculate, combine. Named aggregation maps a new column name to `(input_column, operation)`. `size` counts rows; `count` excludes missing values. A boolean mean is a fraction only after you specify what missing flags mean. We report confirmed builds divided by all output attempts, and separately report unknown flags. An output-level correctness flag and a run-level validation flag answer different questions. These are descriptive observed proportions, not the repository's pass@k estimator.

## Practice

For each backend and family, report attempts, confirmed builds, unknown build flags, and outputs with all runs reported valid. Calculate confirmed build percentage using all output attempts as the denominator. Why must this table use `outputs` rather than `runs`?

## Worked solution

```python
G = ["backend", "family"]
O["built"] = O["did_build"].fillna(False).astype(int)
O["build_unknown"] = O["did_build"].isna().astype(int)
O["all_valid"] = O["are_all_valid"].fillna(False).astype(int)
reliability = O.groupby(G).agg(
    attempts=("output_idx", "size"),
    built=("built", "sum"), unknown=("build_unknown", "sum"),
    all_valid=("all_valid", "sum"))
reliability["build_pct"] = (
    100 * reliability["built"] / reliability["attempts"])
print(reliability.round(2).to_string())
```

**Actual output**

```text
                      attempts  built  unknown  all_valid  build_pct
backend       family                                                
cuda          claude       300    271        0        236      90.33
              gpt          300    289        0        241      96.33
kokkos-cuda   claude       300    260        0        104      86.67
kokkos-openmp claude       300    288        0        253      96.00
              gpt          300    279        0        254      93.00
kokkos-serial claude       300    288        0        254      96.00
              gpt          300    279        0        254      93.00
openmp        claude       300    300        0        278     100.00
              gpt          300    299        0        283      99.67
serial        claude       300    299        0        293      99.67
              gpt          300    297        0        290      99.00
```

**Interpretation**

Build failures often have no run rows, so calculating build rate from runs would remove precisely the failures you need to count. An unknown build flag is not a confirmed build; it also is not proof of compilation failure. Report unknowns explicitly before comparing model families. A high build rate says nothing by itself about numerical correctness or speed.

\newpage

# 6. NumPy arithmetic and task-balanced summaries

## Theory

Vectorization applies arithmetic to a whole Series. Baseline speedup is recorded sequential baseline / candidate runtime; greater than one is faster than that baseline. This is not automatically scaling relative to the same candidate at one thread. Ratios are multiplicative: a geometric mean is `exp(mean(log(ratio)))` and requires strictly positive values. A twofold speedup and a twofold slowdown have geometric mean one, but arithmetic mean 1.25. Raw runtime pooled across tasks mixes problem difficulty with implementation quality.

## Practice

Compute per-run baseline speedup. For each task, backend, family, and configuration, summarize candidates by their median speedup and count. Then compute the geometric mean of those task medians, retaining the number of included tasks. Use explicit `single` for missing thread labels, not an invented thread count.

## Worked solution

```python
V["speedup"] = V["best_sequential_runtime"] / V["runtime"]
V["config"] = V["num_threads"].astype("Int64").astype("string")
V["config"] = V["config"].fillna("single")
task_perf = V.groupby(G + ["config", "name"]).agg(
    median_speedup=("speedup", "median"),
    candidates=("output_idx", "nunique")).reset_index()
task_perf["log_speedup"] = np.log(task_perf["median_speedup"])
overall = task_perf.groupby(G + ["config"]).agg(
    tasks=("name", "nunique"), mean_log=("log_speedup", "mean"))
overall["geomean_speedup"] = np.exp(overall.pop("mean_log"))
print(overall.round(3).to_string())
```

**Actual output**

```text
                             tasks  geomean_speedup
backend       family config                        
cuda          claude single     52            1.182
              gpt    single     55            0.732
kokkos-cuda   claude single     24           13.852
kokkos-openmp claude 1          52            0.456
                     16         54            1.483
                     2          52            0.668
                     32         55            1.376
                     4          52            1.080
                     8          54            1.127
              gpt    1          55            0.423
                     16         56            1.232
                     2          55            0.575
                     32         56            1.339
                     4          55            0.904
                     8          56            0.924
kokkos-serial claude single     52            0.562
              gpt    single     55            0.540
openmp        claude 1          58            1.284
                     16         58            4.925
                     2          58            2.110
                     32         58            2.639
                     4          58            3.284
                     8          58            4.099
              gpt    1          58            1.266
                     16         59            4.258
                     2          58            2.020
                     32         59            2.777
                     4          58            3.025
                     8          59            3.567
serial        claude single     60            1.849
              gpt    single     59            1.782
```

**Interpretation**

This defines a specific estimand: geometric mean across tasks of median valid-candidate baseline speedup, within a configuration. Tasks with no valid candidate are absent, so this is conditional performance. Always show reliability and task coverage alongside it. Different systems may cover different tasks; this table alone is not a fair ranking. The minimum of five candidates would instead measure best-observed performance and has selection bias.

\newpage

# 7. Reshape: long tables, wide tables, and missing cells

## Theory

Long format keeps one measurement per row and works well for grouping and plotting. Wide format puts comparison groups in columns. `pivot` requires unique index/column combinations and raises an error if that assumption fails. `pivot_table` aggregates duplicates, which can hide a modeling mistake if its aggregation is accidental. `melt` reverses a wide layout. A blank cell means no eligible observation under the current policy, not zero speedup.

## Practice

Create a table of OpenMP GPT task speedups with thread configurations as columns. Count tasks having both one- and 32-thread results. Convert that table back to long form. Explain why coverage at both endpoints is insufficient for pairing individual candidates.

## Worked solution

```python
subset = task_perf.loc[(task_perf["backend"] == "openmp") &
                       (task_perf["family"] == "gpt")]
wide = subset.pivot(index="name", columns="config",
                    values="median_speedup")
wide = wide.reindex(columns=["1", "2", "4", "8", "16", "32"])
print(wide.head(4).round(2).to_string())
print("Tasks with both endpoints:",
      len(wide.dropna(subset=["1", "32"])))
long_again = wide.reset_index().melt(
    id_vars="name", var_name="threads", value_name="speedup")
print("Wide and long shapes:", wide.shape, long_again.shape)
```

**Actual output**

```text
config                    1     2     4     8     16     32
name                                                       
00_dense_la_lu_decomp  1.12  2.21  4.15  7.61  12.85  11.76
01_dense_la_solve      0.92  0.94  1.60  2.43   3.21   2.80
02_dense_la_gemm       0.13  0.26  0.51  1.00   1.84   4.33
03_dense_la_axpy       0.97  1.55  1.90  1.91   1.87   1.83
Tasks with both endpoints: 58
Wide and long shapes: (59, 6) (354, 3)
```

**Interpretation**

The median at one thread could include candidates that failed at 32 threads, and vice versa. Dividing these two medians would not compare the same set of candidates. The next lesson joins by candidate first. This is why tidy-table skills are also experimental-design skills.

\newpage

# 8. Validated joins and strong scaling

## Theory

A join matches rows using keys. One-to-one means each key occurs once on each side; many-to-one is appropriate when many observations attach to one metadata row. A many-to-many join multiplies rows and can silently inflate a result. Use `validate` to enforce the intended relationship and `indicator` to audit unmatched rows. Strong scaling holds the task/input fixed and changes CPU resources: S(p) = T(1)/T(p), E(p) = S(p)/p. Here one-thread time is the same generated candidate, not the separate reference implementation.

## Practice

Match valid one-thread and 32-thread OpenMP runs by source file, task index, and output index. Count missing endpoints before discarding unmatched pairs. Compute speedup and efficiency, then summarize candidates within task and tasks within family.

## Worked solution

```python
threads = T.loc[T["backend"].eq("openmp")].copy()
one = threads.loc[threads["num_threads"].eq(1),
                  KEY + ["runtime"]].rename(columns={"runtime": "t1"})
thirtytwo = threads.loc[threads["num_threads"].eq(32),
                       KEY + ["runtime", "name", "family"]]
thirtytwo = thirtytwo.rename(columns={"runtime": "t32"})
audit = one.merge(thirtytwo, on=KEY, how="outer",
                  validate="one_to_one", indicator=True)
print(audit["_merge"].value_counts().to_string())
paired = audit.loc[audit["_merge"].eq("both")].copy()
paired["scaling32"] = paired["t1"] / paired["t32"]
paired["efficiency32"] = paired["scaling32"] / 32
per_task = paired.groupby(["family", "name"]).agg(
    scaling32=("scaling32", "median"),
    candidates=("output_idx", "nunique")).reset_index()
print(per_task.groupby("family")["scaling32"]
      .agg(["count", "median", "min", "max"]).round(3).to_string())
```

**Actual output**

```text
_merge
both          561
right_only      9
left_only       2
        count  median    min     max
family                              
claude     58   2.611  0.005  22.372
gpt        58   3.017  0.011  26.183
```

**Interpretation**

A scaling value below one means 32 threads were slower than one for that candidate. Overheads, workload size, memory bandwidth, or algorithm behavior are possible explanations, not conclusions established by this table. Efficiency above one can occur with superlinear effects or measurement issues; investigate rather than clipping it. Do not apply CPU-thread efficiency to GPU device IDs.

\newpage

# 9. Fairer model-family comparisons

## Theory

Comparisons should use common tasks, backend, and configuration. Candidate index 0 in GPT is not a naturally paired sample with candidate index 0 in Claude. Summarize each family's candidates within a task first, then pair tasks. A runtime ratio `Claude/GPT > 1` means GPT has the smaller median runtime. This descriptive comparison still cannot isolate a causal model effect without comparable hardware, input sizes, compiler settings, prompts, and experiment conditions.

## Practice

Compare GPT and Claude on OpenMP at 32 threads using median valid runtime per task. Restrict to the common task intersection and show the number of tasks each family contributes before matching. Compute the geometric mean of the paired runtime ratios and GPT's win count.

## Worked solution

```python
cmp = T.loc[T["backend"].eq("openmp") &
            T["num_threads"].eq(32)]
medians = cmp.groupby(["name", "family"])["runtime"].median()
comparison = medians.unstack("family")
print("Eligible tasks by family:", comparison.notna().sum().to_dict())
common = comparison.dropna(subset=["gpt", "claude"]).copy()
common["claude_over_gpt"] = common["claude"] / common["gpt"]
ratios = common["claude_over_gpt"].to_numpy()
print("Common tasks:", len(common))
print("Geometric mean Claude/GPT:", round(np.exp(np.log(ratios).mean()), 4))
print("GPT faster tasks:", int((ratios > 1).sum()))
print("Ties:", int((ratios == 1).sum()))
```

**Actual output**

```text
Eligible tasks by family: {'claude': 58, 'gpt': 59}
Common tasks: 57
Geometric mean Claude/GPT: 1.2414
GPT faster tasks: 34
Ties: 0
```

**Interpretation**

A large aggregate ratio can coexist with many losses when a few tasks show very large relative gains. Inspect the paired distribution and categories. This is a comparison among tasks where both families have eligible results. Report excluded tasks; a method that solves fewer tasks should not benefit invisibly from removing hard cases. Do not call this ratio a universal model ranking.

\newpage

# 10. Matplotlib: figures that answer a question

## Theory

Matplotlib uses a Figure containing Axes. Set labels, units, and the reference line explicitly. A log scale makes multiplicative ratios visually comparable: 0.5 and 2 are equally far from one. Histograms reveal spread; a single bar of the mean hides it. An empirical cumulative distribution (ECDF) shows the fraction at or below a value without choosing bins. Save vector PDF for publication and PNG for quick viewing. [Matplotlib quick start](https://matplotlib.org/stable/users/explain/quick_start.html) describes the Figure/Axes interface.

## Practice

Plot paired 32-thread scaling distributions by family, then plot the sorted task runtime ratios from lesson 9. Include a no-change reference at one, readable axis labels, and the sample size. Save both figures. Write one observation that describes the plotted evidence without claiming its cause.

## Worked solution

```python
fig, ax = plt.subplots(figsize=(7, 3.8))
for family, frame in per_task.groupby("family"):
    x = np.sort(frame["scaling32"].to_numpy())
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(x, y, where="post", label=f"{family} (n={len(x)})")
ax.axvline(1, color="black", linestyle="--", linewidth=1)
ax.set(xscale="log", xlabel="32-thread scaling T(1) / T(32)",
       ylabel="Fraction of tasks at or below x", ylim=(0, 1.02))
ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
fig.savefig(ART / "scaling_ecdf.png", dpi=180)
fig.savefig(ART / "scaling_ecdf.pdf")
plt.close(fig)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.scatter(np.arange(1, len(ratios) + 1), np.sort(ratios), s=20)
ax.axhline(1, color="black", linestyle="--", linewidth=1)
ax.set(yscale="log", xlabel="Common tasks, sorted by ratio",
       ylabel="Median runtime: Claude / GPT",
       title=f"OpenMP, 32 threads; {len(ratios)} matched tasks")
ax.grid(alpha=.2); fig.tight_layout()
fig.savefig(ART / "paired_ratios.png", dpi=180)
fig.savefig(ART / "paired_ratios.pdf")
plt.close(fig)
print("Saved two figures as PNG and PDF.")
```

**Actual output**

```text
Saved two figures as PNG and PDF.
```

**Interpretation**

In the ECDF, the height near x = 1 indicates how much of the task set gets no speedup or slows down. Curves farther right tend to indicate better scaling. In the ratio plot, points above one favor GPT. These task-level plots avoid treating six thread configurations or five generated candidates as independent benchmarks.

![Scaling Ecdf](exports/scaling_ecdf.png){width=95%}

![Paired Ratios](exports/paired_ratios.png){width=95%}

\newpage

# 11. Uncertainty: bootstrap the unit you mean

## Theory

A bootstrap resamples observed units with replacement and recalculates a statistic. Here the unit is a matched benchmark task and the statistic is the geometric mean runtime ratio. Resample complete task ratios, preserving the GPT/Claude pairing. Resampling all raw run rows would pretend correlated candidates/configurations were independent. A 95% bootstrap interval is a repeated-sampling procedure, not a 95% probability statement about a fixed unknown value. A task bootstrap describes sensitivity to the task mix under a task-sampling model; it is not timing noise or uncertainty over all future programs.

## Practice

With seed 42, bootstrap the task-level runtime ratios 5,000 times using NumPy. Calculate a percentile interval by working in log space. Compare the interval with one. State which uncertainty this does and does not represent.

## Worked solution

```python
rng = np.random.default_rng(42)
log_ratios = np.log(ratios)
B = 5000
resampled = rng.choice(log_ratios,
                       size=(B, len(log_ratios)), replace=True)
boot_gm = np.exp(resampled.mean(axis=1))
ci_low, ci_high = np.quantile(boot_gm, [.025, .975])
point = np.exp(log_ratios.mean())
print(f"Geometric mean: {point:.4f}")
print(f"95% task-bootstrap percentile interval: "
      f"[{ci_low:.4f}, {ci_high:.4f}]")
print("Interval includes 1:", bool(ci_low <= 1 <= ci_high))
```

**Actual output**

```text
Geometric mean: 1.2414
95% task-bootstrap percentile interval: [0.7971, 1.9020]
Interval includes 1: True
```

**Interpretation**

If the interval includes one, these data do not show a clear aggregate direction under this resampling scheme; that does not establish equivalence. If it excludes one, the experimental comparability and selection limitations still apply. Tasks may be clustered by problem category, so independent task resampling can understate dependence. A fixed benchmark suite may call only for descriptive reporting; define your target population before treating an interval as inferential.

\newpage

# 12. Export results and make the analysis rerunnable

## Theory

A result is easier to audit when its table, plot, provenance, and analysis policy travel together. CSV is widely readable but does not preserve all pandas dtypes. Parquet preserves types and is efficient, but requires an engine such as pyarrow. Keep source filenames and explicit selection rules. Avoid storing an unlabeled number like “speedup = 2.3” with no baseline, statistic, or denominator.

## Practice

Export reliability and matched comparisons, save source hashes and environment versions, and create a short machine-readable methods record. Verify that reading back the comparison CSV gives the same row count.

## Worked solution

```python
import platform, matplotlib
reliability.reset_index().to_csv(ART / "reliability.csv", index=False)
common.reset_index().to_csv(ART / "matched_tasks.csv", index=False)
manifest.to_csv(ART / "source_manifest.csv", index=False)
methods = {
    "selection": "version == real; real2 excluded, not superseded",
    "timing_policy": "did_run & is_valid & finite positive runtime",
    "comparison": "OpenMP, 32 threads, common task intersection",
    "statistic": "geomean of task median runtime Claude/GPT",
    "n_tasks": len(common), "ratio": float(point),
    "bootstrap_seed": 42, "bootstrap_resamples": B,
    "percentile_interval": [float(ci_low), float(ci_high)],
    "python": platform.python_version(), "pandas": pd.__version__,
    "numpy": np.__version__, "matplotlib": matplotlib.__version__
}
(ART / "methods.json").write_text(json.dumps(methods, indent=2))
back = pd.read_csv(ART / "matched_tasks.csv")
assert len(back) == len(common)
print(json.dumps(methods, indent=2))
```

**Actual output**

```text
{
  "selection": "version == real; real2 excluded, not superseded",
  "timing_policy": "did_run & is_valid & finite positive runtime",
  "comparison": "OpenMP, 32 threads, common task intersection",
  "statistic": "geomean of task median runtime Claude/GPT",
  "n_tasks": 57,
  "ratio": 1.2413736782023366,
  "bootstrap_seed": 42,
  "bootstrap_resamples": 5000,
  "percentile_interval": [
    0.7971487709998532,
    1.9019939723425752
  ],
  "python": "3.12.3",
  "pandas": "3.0.5",
  "numpy": "2.5.1",
  "matplotlib": "3.11.1"
}
```

**Interpretation**

For a paper, add hardware, compiler versions and flags, problem sizes, prompt/generation settings, timing protocol, and exact run-version decisions. Filename labels and the extracted tables do not establish that these were controlled. Keep this course's descriptive metrics distinct from formal ParEval pass@k/speedup@k metrics implemented elsewhere in the repository.

\newpage

# 13. Capstone: write a defensible research observation

## Theory

Good observations connect a question, a defined subset, a statistic, and a limitation. “GPT is faster” omits all four. A useful report separates reliability (can the output build and validate?) from conditional performance (how fast are eligible outputs?). A median is robust to extreme candidates; it does not repair selection bias. Descriptive patterns suggest follow-up experiments; they do not prove mechanisms.

## Practice

Write a 150-word mini-report on OpenMP at 32 threads. Include matched task coverage, the geometric mean runtime ratio, the bootstrap interval, and how many tasks favor GPT. Add two limitations and propose one follow-up measurement. Extend the analysis by problem category; keep category sample sizes visible.

## Worked solution

```python
category_map = tasks[["name", "problem_type"]].drop_duplicates()
category_comparison = common.reset_index().merge(
    category_map, on="name", validate="one_to_one")
category_comparison["log_ratio"] = np.log(
    category_comparison["claude_over_gpt"])
by_category = category_comparison.groupby("problem_type").agg(
    tasks=("name", "nunique"), mean_log=("log_ratio", "mean"))
by_category["ratio"] = np.exp(by_category.pop("mean_log"))
print(by_category.round(3).to_string())
print(f"At 32 OpenMP threads, {len(common)} tasks have eligible "
      f"results for both filename-labeled model families. "
      f"The geometric mean of task median Claude/GPT runtime "
      f"ratios is {point:.3f}, with a task-bootstrap percentile "
      f"interval [{ci_low:.3f}, {ci_high:.3f}]. "
      f"GPT has lower median runtime on {(ratios > 1).sum()} "
      f"of these tasks. This comparison excludes invalid or "
      f"missing timings and is conditional on joint coverage.")
```

**Actual output**

```text
              tasks  ratio
problem_type              
dense_la          5  6.534
fft               2  0.323
geometry          5  2.340
graph             5  0.508
histogram         5  0.702
reduce            5  2.472
scan              5  0.969
search            5  0.915
sort              5  0.748
sparse_la         5  0.559
stencil           5  0.514
transform         5  7.201
At 32 OpenMP threads, 57 tasks have eligible results for both filename-labeled model families. The geometric mean of task median Claude/GPT runtime ratios is 1.241, with a task-bootstrap percentile interval [0.797, 1.902]. GPT has lower median runtime on 34 of these tasks. This comparison excludes invalid or missing timings and is conditional on joint coverage.
```

**Interpretation**

Suggested continuation: “The interval reflects resampling of tasks, not repeated timing variability. Hardware and experiment-version comparability need to be confirmed before attributing differences to model family. Category summaries show whether the aggregate is dominated by particular workloads, but small categories are unstable. A follow-up should rerun identical inputs and fixed candidate implementations under controlled settings, save per-repetition timings, and retain correctness checks.”

\newpage

# Optional extensions: seaborn and SciPy

These examples use the objects created in the core lessons. They are optional and were not executed in the core course environment. Install with `%pip install seaborn scipy` in a notebook cell, then restart the kernel if needed and rerun earlier cells.

## seaborn: a compact category plot

Seaborn accepts long-format DataFrames and handles categorical grouping. Here each point is already a task-level summary. The box summarizes the distribution across tasks; it is not a confidence interval. A log axis is appropriate for positive multiplicative ratios. See the [categorical plotting guide](https://seaborn.pydata.org/tutorial/categorical.html).

**Practice:** Plot the per-task 32-thread scaling distributions by family, showing both summaries and individual tasks.

**Solution:**

```python
import seaborn as sns
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=per_task, x="family", y="scaling32",
            color="lightgray", ax=ax)
sns.stripplot(data=per_task, x="family", y="scaling32",
              jitter=False, alpha=.5, ax=ax)
ax.set_yscale("log")
ax.axhline(1, color="black", linestyle="--")
ax.set_ylabel("Task median T(1) / T(32)")
fig.tight_layout()
plt.show()
```

**Check:** The number of points per family equals the task counts in lesson 8, not the number of raw runs. Avoid letting a plot silently average raw runs or draw confidence intervals over correlated configurations. Seaborn distinguishes uncertainty intervals from spread intervals; see its [error-bar tutorial](https://seaborn.pydata.org/tutorial/error_bars.html).

## SciPy: reuse a statistical implementation

SciPy supplies statistical estimators and resampling methods. For a paired comparison, keep the two time arrays aligned and set `paired=True` so the same sampled indices apply to both arrays. The [bootstrap reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) documents this behavior. The default interval method may differ from our NumPy percentile method, so request the method explicitly.

**Practice:** Reproduce the task-bootstrap estimate using the two aligned runtime arrays.

**Solution** (uses the modern `rng` parameter):

```python
from scipy.stats import bootstrap

def geometric_ratio(claude, gpt, axis=-1):
    return np.exp(np.mean(np.log(claude / gpt), axis=axis))

result = bootstrap(
    (common["claude"].to_numpy(), common["gpt"].to_numpy()),
    geometric_ratio, paired=True, vectorized=True,
    method="percentile", n_resamples=5000,
    confidence_level=.95, rng=np.random.default_rng(42)
)
print(result.confidence_interval)
```

**Check:** The interval should be close to lesson 11; library implementations can consume random numbers differently. The interpretation and task-sampling limitations are unchanged. A statistical library does not choose the scientific unit of analysis for you.

# Quick reference and debugging

| Need | Pattern |
|:--|:--|
| Inspect | `df.shape`, `df.info()`, `df.head()` |
| Pick columns | `df[["name", "runtime"]]` |
| Filter rows | `df.loc[mask, columns].copy()` |
| Missing counts | `df.isna().sum()` |
| Numerical conversion | `pd.to_numeric(s, errors="coerce")` |
| Frequencies | `s.value_counts(dropna=False)` |
| Grouped summary | `df.groupby(keys).agg(...)` |
| Group value on every row | `df.groupby(keys)[col].transform("median")` |
| Safe join | `a.merge(b, on=keys, validate="one_to_one")` |
| Long to wide | `df.pivot(index=..., columns=..., values=...)` |
| Wide to long | `df.melt(id_vars=..., value_name=...)` |
| Save a table | `df.to_csv(path, index=False)` |

**`KeyError`**: print `df.columns`; check the table level and spelling. **Ambiguous truth value**: replace `and` with `&` and parenthesize comparisons. **Join unexpectedly increases rows**: inspect duplicate keys and use `validate`. **Setting a value seems not to stick**: use `.loc[mask, col] = value` on the intended table, not chained indexing. **`pivot` fails**: inspect duplicate combinations; do not aggregate them until you know why they exist. **Infinite speedup**: audit zero/non-finite runtimes and baselines. **Different results after rerunning**: restart the kernel, verify source hashes, and check run-selection rules and random seeds.

## Further practice, with solution sketches

1. **Task coverage:** Which tasks have no eligible run in a chosen backend/family? Solution: take task names from the selected `tasks` slice and subtract names from the corresponding `T` slice. Keep the version filter identical on both sides.
2. **Candidate imbalance:** Which task/configuration groups have fewer than five eligible candidates? Solution: filter `task_perf["candidates"] < 5`; summarize counts by backend/family/configuration. Missing candidates can bias speed comparisons.
3. **Within-task normalization:** Add runtime divided by the task/configuration median. Solution: `T["runtime"] / T.groupby(["source_file", "name", "num_threads"], dropna=False)["runtime"].transform("median")`. `dropna=False` retains non-threaded groups.
4. **Version sensitivity:** Repeat with an explicit file list that includes one chosen Kokkos-CUDA version for each family. Solution: replace the version policy, rerun from lesson 4, and report how coverage and estimates change. Never assume `real2` is a later independent repeat just because of its name.

# Sources and provenance

Examples and interpretations were written for this repository. Core solutions were executed sequentially against the local JSON snapshot; the PDF prints their actual outputs. The companion solution notebook contains the same executed cells and figures. The optional library examples are documented recipes, not claimed executed checks.

Official references checked on 6 October 2026:

- [pandas introductory tutorials](https://pandas.pydata.org/docs/getting_started/intro_tutorials/index.html): table operations and further exercises.
- [pandas groupby guide](https://pandas.pydata.org/docs/user_guide/groupby.html): split/apply/combine and aggregation.
- [pandas merge reference](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html): join validation and indicators.
- [NumPy beginner guide](https://numpy.org/doc/stable/user/absolute_beginners.html): arrays and numerical operations.
- [Matplotlib quick start](https://matplotlib.org/stable/users/explain/quick_start.html): Figure/Axes and plotting.
- [Jupyter running guide](https://docs.jupyter.org/en/latest/running.html): notebook launch and workflow.
- [seaborn categorical plots](https://seaborn.pydata.org/tutorial/categorical.html) and [error bars](https://seaborn.pydata.org/tutorial/error_bars.html).
- [SciPy bootstrap reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).

Local evidence: `results_after_running/as_json/*.json`; `drivers/cpp/models/serial-driver.cc`, `omp-driver.cc`, `cuda-driver.cu`, `kokkos-serial-driver.cc`, and `kokkos-cuda-driver.cc` for runtime units and aggregation. Hashes are recorded in `exports/source_manifest.csv`.
