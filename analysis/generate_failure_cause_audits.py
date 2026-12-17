"""Regenerate the three non-logical failure audits from saved evaluation records.

The rules below encode a manual review of the generated programs and their saved
compiler/run diagnostics. They deliberately classify ambiguous mechanisms as
suspected or unresolved instead of treating a timeout or signal as a proof.
"""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re


ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ROOT / "results_after_running/error_subset"
BACKENDS = ("CUDA", "OpenMP", "Serial")


def load(kind):
    rows = []
    key = kind.replace("-", "_")
    for model in ("claude", "gpt"):
        path = SUBSETS / f"{model}-{kind}.json"
        for task in json.loads(path.read_text()):
            for item in task[key]:
                output = item["output"]
                rows.append(dict(model=model, problem=task["name"],
                                 index=item["output_index"], backend=item["backend"],
                                 output=output, code=output["generated_output"],
                                 hash=sha256(output["generated_output"].encode()).hexdigest()[:12]))
    return rows


def first_error(stderr):
    for line in stderr.splitlines():
        if re.search(r"\berror:|fatal error:", line, re.I):
            return line.strip()
    return "No compiler error line retained"


def comp_label(row):
    e = first_error(row["output"]["compile_stderr"])
    code = row["code"]
    if "atomic_increment" in e:
        return "Unavailable Kokkos atomic symbol", "Kokkos API usage", "High", "`Kokkos::atomic_increment` is reported absent by this backend compiler."
    if "BXor" in e:
        return "Unavailable Kokkos XOR reducer", "Kokkos API usage", "High", "`Kokkos::BXor` is reported absent."
    if "sort_by_key" in e:
        return "Unavailable sort-by-key API", "Kokkos API usage", "High", "`Kokkos::Experimental::sort_by_key` is reported absent."
    if "no matching function for call to" in e and "sort(" in e:
        return "Unsupported sort comparator call", "Kokkos API usage", "High", "The compiler rejects the generated `Kokkos::sort(view, comparator)` call."
    if "no member \"swap\"" in e or "‘swap’ is not a member" in e:
        return "Unavailable Kokkos swap symbol", "Kokkos API usage", "High", "`Kokkos::swap` is reported absent."
    if "decltype qualifier" in e or "‘decltype’ evaluates to" in e:
        return "Reference type used as a View class", "C++ type construction", "High", "`decltype(view)` yields a reference; its nested type cannot be accessed directly."
    if "HostMirror" in e:
        return "Invalid View HostMirror access", "C++ type construction", "High", "Compiler reports no `HostMirror` member on the generated View type."
    if "MDRangePolicy" in e:
        return "Invalid MDRangePolicy construction", "Kokkos API usage", "High", "The requested `MDRangePolicy` constructor has no matching instance."
    if "extended __host__ __device__ lambda" in e:
        return "Nested CUDA device lambda", "CUDA kernel/type construction", "High", "CUDA rejects a device lambda inside a generic lambda."
    if ".cudafe1.stub.c" in e:
        if "sort(" in code and "struct " in code:
            return "Local comparator rejected by CUDA sort", "CUDA kernel/type construction", "Medium", "The CUDA generated stub cannot name the function-local comparator type used by `Kokkos::sort`."
        if "struct " in code:
            return "Local functor/type rejected by CUDA", "CUDA kernel/type construction", "Medium", "CUDA generated stub reports invalid template arguments involving a function-local functor/type; the saved diagnostic does not isolate a source line."
        return "CUDA generated-stub template failure", "CUDA kernel/type construction", "Low", "CUDA generated stub reports invalid template arguments; exact source construct is not isolated."
    return "Unresolved compiler failure", "Unresolved mechanism", "Low", "The retained first compiler error does not match an audited pattern."


def runtime_label(row):
    p = row["problem"]
    if p == "00_dense_la_lu_decomp":
        return "Host read of a CUDA device View", "Memory-space access", "High", "The host statement `pivot = A(k,k)` precedes the kernel; run stderr explicitly says `Kokkos::View ERROR: attempt to access inaccessible memory space (label=\"A\")`, exit -6."
    if p == "10_geometry_convex_hull":
        return "Unresolved CUDA segmentation fault", "Unresolved mechanism", "Low", "Exit -11 with no fault location. The reduction result is used as `hostPoints(angleChoice)` and later as `hostPoints(next)` without bounds checks; an invalid index is plausible but unconfirmed."
    return "Unresolved CPU segmentation/abort", "Unresolved mechanism", "Low", "Serial exits -11; OpenMP includes -11 and -6 across thread counts. No stack trace or sanitizer result identifies the failing expression."


def tle_label(row):
    p = row["problem"]
    if "graph_" in p:
        return "Max reducer prevents convergence", "Nonterminating convergence loop", "High", "`while (changed)` uses `Kokkos::Max<int>(changed)`; when no thread sets 1, the reducer's identity is `INT_MIN`, still nonzero."
    note = "The generated transform has an output-frequency loop and an inner loop over all input samples, giving O(N²) work; at least one saved run times out."
    if row["backend"] == "OpenMP":
        exits = [(x.get("num_threads"), x["exit_code"]) for x in row["output"]["runs"]]
        passed = [str(n) for n, code in exits if code == 0]
        if passed:
            note += f" OpenMP runs with {', '.join(passed)} threads exit normally, supporting a runtime cost explanation."
    note += " No performance trace isolates the exact bottleneck."
    return "Quadratic DFT instead of FFT", "Algorithmic cost", "Medium", note


def table(rows, model, detailed=True):
    group = defaultdict(list)
    for r in rows:
        if r["model"] == model:
            group[r["label"] if detailed else r["broad"]].append(r)
    out = ["| Source | # CUDA | # OpenMP | # Serial | # Problems |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for label, records in sorted(group.items(), key=lambda x: (-len(x[1]), x[0])):
        c = Counter(r["backend"] for r in records)
        out.append(f"| {label} | {c['CUDA']} | {c['OpenMP']} | {c['Serial']} | {len(set(r['problem'] for r in records))} |")
    records = [r for r in rows if r["model"] == model]
    c = Counter(r["backend"] for r in records)
    display_model = "GPT" if model == "gpt" else "Claude"
    out.append(f"| **Total {display_model} evaluations** | **{c['CUDA']}** | **{c['OpenMP']}** | **{c['Serial']}** | **{len(set(r['problem'] for r in records))} distinct** |")
    return "\n".join(out)


def audit(rows, compilation=False):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["model"], r["problem"], r["index"], r["label"], r["broad"], r["confidence"], r["note"], r["hash"])].append(r)
    out = ["| Model | Problem | Output | Failing backends | Broad source | Source | Confidence | Evidence |",
           "| --- | --- | ---: | --- | --- | --- | --- | --- |"]
    for key, rs in sorted(grouped.items()):
        model, problem, index, label, broad, confidence, note, code_hash = key
        backends = ", ".join(b for b in BACKENDS if any(r["backend"] == b for r in rs))
        if compilation:
            examples = []
            for r in sorted(rs, key=lambda r: BACKENDS.index(r["backend"])):
                error = first_error(r["output"]["compile_stderr"])
                error = re.sub(r"/tmp/[^/:()]+/generated-code\.hpp", "generated-code.hpp", error)
                error = re.sub(r"/tmp/tmpxft_[^/:()]+\.cudafe1\.stub\.c", "CUDA generated stub", error)
                error = error.split(": error:", 1)[-1].strip() if ": error:" in error else error
                examples.append(f"{r['backend']}: {error[:145]}")
            note += " First error: " + "; ".join(examples) + "."
        note += f" Code SHA-256 prefix `{code_hash}`."
        display_model = "GPT" if model == "gpt" else "Claude"
        out.append(f"| {display_model} | {problem} | {index} | {backends} | {broad} | {label} | {confidence} | {note.replace('|', '&#124;')} |")
    return "\n".join(out)


def definitions(rows):
    meanings = {
        "Memory-space access": "A host expression dereferences memory allocated in the CUDA device memory space.",
        "Unresolved mechanism": "The saved exit status or diagnostic does not identify a unique root cause; additional instrumentation is needed.",
        "Kokkos API usage": "The generated call or named member is absent or incompatible with the Kokkos installation used by this backend.",
        "C++ type construction": "The generated C++ declaration or type expression is invalid independently of runtime behavior.",
        "CUDA kernel/type construction": "CUDA compilation rejects a function-local type, nested lambda, or generated kernel template; the exact source construct is qualified by confidence.",
        "Nonterminating convergence loop": "A loop termination variable cannot become zero because the chosen reduction identity is nonzero.",
        "Algorithmic cost": "The generated algorithm performs asymptotically more work than the intended algorithm and exceeds the saved runtime limit.",
    }
    labels = sorted(set(r["broad"] for r in rows))
    out = ["| Broad source | Meaning |", "| --- | --- |"]
    out += [f"| {s} | {meanings[s]} |" for s in labels]
    out += ["", "| Detailed source | Broad source | Meaning in this dataset |", "| --- | --- | --- |"]
    for label in sorted(set(r["label"] for r in rows)):
        r = next(r for r in rows if r["label"] == label)
        out.append(f"| {label} | {r['broad']} | {r['note']} |")
    return "\n".join(out)


def write(kind, title, intro, labeler, filename, extra):
    rows = load(kind)
    for r in rows:
        r["label"], r["broad"], r["confidence"], r["note"] = labeler(r)
    assert len(rows) == {"runtime-errors": 8, "compilation-errors": 145, "time-limit-exceeded": 60}[kind]
    output = [f"# {title}", "", intro, "",
              "Each backend evaluation is counted once, in its recorded outcome category. `# Problems` counts distinct benchmark problem names **within a model and source row**; problem counts across rows may overlap. Output indices are zero-based. A program appearing on several backends contributes one evaluation per backend. These are classifications of saved outcomes, not fresh reruns.", "",
              "## Claude cause table", "", table(rows, "claude"), "",
              "## GPT cause table", "", table(rows, "gpt"), "",
              "## Broader cause groups", "", "### Claude", "", table(rows, "claude", False), "",
              "### GPT", "", table(rows, "gpt", False), "",
              "## What the source labels mean", "", definitions(rows), "",
              "## Evidence and counting rules", "", extra, "",
              "## Program-level audit", "", audit(rows, kind == "compilation-errors"), "",
              "## Cross-check files", "",
              f"- [`claude-{kind}.json`](../results_after_running/error_subset/claude-{kind}.json) and [`gpt-{kind}.json`](../results_after_running/error_subset/gpt-{kind}.json) contain the full generated code and stored diagnostics.",
              "- Inspect the corresponding `drivers/cpp/benchmarks/<problem_type>/<problem>/kokkos.cc` for the validator and `baseline.hpp` for the reference algorithm.", ""]
    path = ROOT / "analysis" / filename
    path.write_text("\n".join(output))
    print(path.relative_to(ROOT), len(rows), "evaluations", len(set((r['model'],r['problem'],r['index']) for r in rows)), "programs")


if __name__ == "__main__":
    write("runtime-errors", "Runtime-error cause audit",
          "This audit covers **8 failed backend evaluations of 7 generated programs across 3 benchmark problems**. All eight records built successfully but terminated abnormally. A signal or abort is the observed outcome; a cause is assigned only where the saved stderr and source support it.",
          runtime_label, "kokkos_runtime_error_causes.md",
          "- The LU CUDA logs contain an explicit Kokkos inaccessible-memory-space error. The unannotated OpenMP initialization warning is incidental.\n- GPT's CUDA hull and CPU linear-solver records retain exit codes but no useful stack trace; their exact fault sites remain unresolved. The hull's unchecked reduction indices are a hypothesis, not a confirmed cause.\n- High confidence means source and stderr directly identify the mechanism. Low confidence means only the failure mode and candidate code path are available.")
    write("compilation-errors", "Compilation-error cause audit",
          "This audit covers **145 failed backend evaluations of 88 generated programs**. Claude contributes 64 evaluations over 12 problems and GPT contributes 81 over 18 problems. Labels are based on the first relevant compiler error plus the generated source. Later template cascade messages are not counted as separate causes.",
          comp_label, "kokkos_compilation_error_causes.md",
          "- The first `error:` line is extracted from each saved `compile_stderr`. CUDA may report errors in an nvcc-generated `.cudafe1.stub.c`; these cases are grouped conservatively by the source construct involved.\n- `Kokkos::sort(view, comparator)` can compile on one backend and fail on another; each backend's actual saved compiler result is counted independently. A successful build on a different backend is not an error record.\n- `Unavailable` means the compiler for the recorded build did not find that member. It does not claim the name is absent in every Kokkos version or installation.\n- High confidence denotes a direct diagnostic at the generated code. Medium/Low denotes CUDA stub failures whose exact root was not independently reproduced.")
    write("time-limit-exceeded", "Time-limit-exceeded cause audit",
          "This audit covers **60 backend evaluations with at least one timed-out run, spanning 29 generated programs and 5 benchmark problems**. Every saved record has `tle: true` and at least one exit code 124. CUDA has two timed-out graph evaluations; the FFT timeouts occur on OpenMP and Serial. Some OpenMP thread-count runs within a timed-out evaluation still exit normally.",
          tle_label, "kokkos_time_limit_exceeded_causes.md",
          "- The graph programs all use `Kokkos::Max<int>` to decide whether label propagation has converged. Its identity is `INT_MIN`, so an iteration with no updates leaves `changed` nonzero and the loop continues. This source-level proof explains the observed timeout.\n- The FFT-labeled programs directly compute a DFT with two nested loops, O(N²), while the validator uses 1024 elements. Most OpenMP evaluations time out at lower thread counts but exit normally at higher counts, supporting a performance explanation. Saved results lack per-kernel timing, so this is medium confidence.\n- Exit code 124 establishes that the runner enforced its time limit for a run; it does not distinguish a hang from excessive runtime without code inspection. An OpenMP evaluation can include both exit 124 and exit 0 runs.")
