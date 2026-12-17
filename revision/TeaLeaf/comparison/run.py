"""Compare one cg_calc_p sample with the serial kernel and the original Kokkos app."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TEA = HERE.parent
TPL = TEA.parents[1] / "tpl"
PREFIX = {"openmp": TPL / "kokkos-prebuilt/build", "cuda": TPL / "cudaKokkos",
          "serial": TEA / "build/kokkos-serial"}
SPACE = {"openmp": "OpenMP", "serial": "Serial", "cuda": "Cuda"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=SPACE)
    parser.add_argument("candidate", type=Path, help="self-contained C++ function file")
    parser.add_argument("--kokkos-prefix", type=Path, help="installed Kokkos prefix")
    parser.add_argument("--output-dir", type=Path, default=TEA / "build/comparisons",
                        help="parent directory for unique per-run results")
    parser.add_argument("--threads", type=int, default=4, help="OpenMP runtime threads")
    args = parser.parse_args()
    if not args.candidate.is_file() or args.threads < 1:
        parser.error("supply an existing candidate file and a positive thread count")
    prefix = (args.kokkos_prefix or PREFIX[args.backend]).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{args.backend}-", dir=args.output_dir.resolve()))
    print(f"Results in {out}", flush=True)
    source = out / "candidate.cpp"
    shutil.copyfile(args.candidate, source)
    build = out / "build"
    threads = args.threads if args.backend == "openmp" else 1
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), KOKKOS_NUM_THREADS=str(threads), OMP_PROC_BIND="false")
    row = dict(sample=args.candidate.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               backend=args.backend, omp_threads=threads, reference="not_run", expected="",
               original_actual="", candidate_build="not_run", kernel="not_run",
               application="not_run", candidate_actual="", overall="setup_error")

    def command(name, cmd, timeout=180):
        print(name, flush=True)
        with (out / (name + ".log")).open("w") as log:
            try:
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=out,
                                      env=env, timeout=timeout)
            except subprocess.TimeoutExpired:
                print(f"Timeout after {timeout}s", file=log)
                return False
        return proc.returncode == 0

    def application(name):
        report = out / (name + ".out")
        ok = command(name, [build / "kokkos-tealeaf", "--in", TEA / "Benchmarks/tea_bm_1.in",
                            "--problems", TEA / "tea.problems", "--out", report])
        log = report.read_text(errors="replace") if report.exists() else ""
        values = {}
        for key in ("Expected", "Actual"):
            match = re.search(rf"^\s*{key}\s+(\S+)", log, re.M)
            if match:
                values[key] = float(match[1])
        valid = (ok and "Outcome: PASSED" in log and
                 f"Backend space: {SPACE[args.backend]}\n" in log and
                 all(math.isfinite(values.get(k, math.nan)) for k in ("Expected", "Actual")))
        return valid, values

    try:
        cmake = ["cmake", "-S", TEA, "-B", build, "-DMODEL=kokkos", "-DENABLE_MPI=OFF",
                 "-DBUILD_TESTING=OFF", "-DCMAKE_BUILD_TYPE=Release", f"-DKOKKOS_IN_PACKAGE={prefix}"]
        if args.backend == "cuda":
            cmake.append(f"-DCMAKE_CXX_COMPILER={prefix}/bin/nvcc_wrapper")
        compile_cmd = ["cmake", "--build", build, "--parallel", "3"]
        if not command("configure_original", cmake) or not command("build_original", compile_cmd, 900):
            return 2
        ok, control = application("original")
        row.update(reference="pass" if ok else "error", expected=control.get("Expected", ""),
                   original_actual=control.get("Actual", ""))
        if not ok:
            return 2
        if not command("configure_candidate", cmake + [f"-DTEALEAF_CG_CANDIDATE={source}"]):
            return 2
        if not command("build_candidate", compile_cmd, 900):
            row.update(candidate_build="fail", overall="fail")
            return 1
        row["candidate_build"] = "pass"
        kernel_ok = command("kernel", [build / "comparison/compare_kernel"])
        kernel_log = (out / "kernel.log").read_text(errors="replace").splitlines()
        kernel_ok = kernel_ok and f"Backend: {SPACE[args.backend]}" in kernel_log and "Kernel: PASS" in kernel_log
        ok, trial = application("candidate")
        value = trial.get("Actual", math.nan)
        # The stock deck has a positive reference. Apply its 0.001% limit to both comparisons.
        app_ok = (ok and control["Expected"] == trial["Expected"] and
                  abs(value - control["Actual"]) < 1e-5 * abs(control["Actual"]))
        row.update(kernel="pass" if kernel_ok else "fail", application="pass" if app_ok else "fail",
                   candidate_actual=trial.get("Actual", ""), overall="pass" if kernel_ok and app_ok else "fail")
        return 0 if kernel_ok and app_ok else 1
    finally:
        with (out / "result.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerow(row)
        print(f"Original: {row['original_actual']}   Candidate: {row['candidate_actual']}")
        print(f"Kernel: {row['kernel']}   Application: {row['application']}   Overall: {row['overall']}")
        print(f"See {out}/result.csv and the per-stage logs.")


if __name__ == "__main__":
    sys.exit(main())
