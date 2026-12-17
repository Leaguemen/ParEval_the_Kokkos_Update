"""ParEval's cg_calc_p benchmark also checks the actual TeaLeaf CG solver."""
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from cpp.cpp_driver_wrapper import CppDriverWrapper, resolve_kokkos_build
from driver_wrapper import BuildOutput, GeneratedTextResult, RunOutput

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision.TeaLeaf.comparison import run as tea


class TeaLeafDriver(CppDriverWrapper):
    native_drivers = {"serial": "serial-driver.cc", "omp": "omp-driver.cc", "cuda": "cuda-driver.cu"}

    def test_all_outputs_in_prompt(self, prompt, kokkos_build="openMP"):
        # One control build per backend. Subsequent submissions only recompile
        # the candidate and relink both executables in this private build tree.
        with tempfile.TemporaryDirectory(dir=self.scratch_dir) as tmp:
            self.work = Path(tmp).resolve()
            self.build = self.work / "build"
            if self.parallelism_model == "kokkos":
                self.backend = kokkos_build.lower()
            else:
                self.backend = "openmp" if self.parallelism_model == "omp" else self.parallelism_model
            self.controls = []
            return super().test_all_outputs_in_prompt(prompt, kokkos_build)

    def _command(self, cmd, timeout, **kwargs):
        logging.debug("TeaLeaf command: %s", cmd)
        return subprocess.run(cmd, cwd=self.work, capture_output=True, text=True,
                              errors="replace", timeout=timeout, **kwargs)

    def _setup(self, benchmark, size):
        model = self.parallelism_model
        prefix = None
        if model == "kokkos":
            config = resolve_kokkos_build(self.kokkos_build, Path.cwd())
            prefix = (config["install_root"] if os.getenv(config["install_env"])
                      else tea.PREFIX[self.backend])
            model_driver = config["model_driver"]
        else:
            model_driver = Path.cwd() / "cpp/models" / self.native_drivers[model]
        configure = tea.configure_command(self.build, prefix, self.backend, model)
        self.compile_cmd = ["cmake", "--build", self.build, "--parallel", "3"]

        def setup_command(cmd):
            result = self._command(cmd, self.build_timeout)
            if result.returncode:
                raise RuntimeError(f"TeaLeaf {model} setup failed.\n{result.stdout}{result.stderr}")

        setup_command(configure)
        setup_command(self.compile_cmd)
        for params in self.launch_configs["params"]:
            proc, valid, values = self._application(params)
            if not valid:
                raise RuntimeError(f"TeaLeaf {self.backend} control failed.\n{proc.stdout}{proc.stderr}")
            self.controls.append(values)

        self.source = self.work / "generated-code.hpp"
        setup_command(configure + [
            f"-DTEALEAF_CG_CANDIDATE={self.source}",
            f"-DPAREVAL_BENCHMARK={Path(benchmark).resolve()}",
            f"-DPAREVAL_MODEL_DRIVER={model_driver}",
            f"-DDRIVER_PROBLEM_SIZE={size}",
        ])
        # Benchmark or backend compilation errors are setup failures, not model failures.
        setup_command(self.compile_cmd + ["--target", "pareval_harness"])

    def _application(self, params):
        report = self.work / "tea.out"
        report.unlink(missing_ok=True)
        threads = str(params.get("num_threads", 1))
        env = dict(os.environ, OMP_NUM_THREADS=threads, OMP_PROC_BIND="false")
        model = self.parallelism_model
        if model == "kokkos":
            env["KOKKOS_NUM_THREADS"] = threads
            if "device_id" in params:
                env["KOKKOS_DEVICE_ID"] = str(params["device_id"])
        elif model == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = str(params.get("device_id", 0))
        proc = self._command(tea.application_command(self.build, report, model), self.run_timeout, env=env)
        valid, values = tea.read_report(report, self.backend, proc.returncode == 0, model)
        return proc, valid, values

    def test_single_output(self, prompt, output, test_driver_file, problem_size, kokkos_build="openMP"):
        if self.dry:
            runs = [RunOutput(0, "", "", params) for params in self.launch_configs["params"]]
            return GeneratedTextResult(True, BuildOutput(0, "", ""), runs)
        if not self.controls:
            self._setup(test_driver_file, problem_size)

        # TeaLeaf provides the model-specific declaration and headers. Preserve
        # the generator's exact output, including its original line breaks.
        self.source.write_text(output)
        try:
            proc = self._command(self.compile_cmd, self.build_timeout)
            build = BuildOutput(proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as exc:
            build = BuildOutput(124, "", str(exc))
        if not build.did_build:
            if self.display_build_errors:
                logging.error("%s", build.stderr)
            return GeneratedTextResult(True, build)

        runs = []
        for params, control in zip(self.launch_configs["params"], self.controls):
            run = self.run(self.build / "comparison/compare_kernel", **params)
            kernel_ok = run.exit_code == 0 and run.is_valid and "Kernel: PASS" in run.stdout.splitlines()
            kind = "Kokkos" if self.parallelism_model == "kokkos" else "Native"
            original_time = next((float(line.split()[1]) for line in run.stdout.splitlines()
                                  if line.startswith(f"Original{kind}: ")), None)
            try:
                proc, valid, trial = self._application(params)
                app_ok = valid and tea.agrees(control, trial)
                run.stderr += proc.stderr
                run.exit_code = run.exit_code or proc.returncode
            except subprocess.TimeoutExpired as exc:
                app_ok, trial = False, {}
                run.exit_code = 124
                run.stderr += str(exc)
            run.config[f"original_{kind.lower()}_runtime"] = original_time
            run.config.update(kernel_passed=bool(kernel_ok), application_passed=app_ok,
                              backend=self.backend, expected=control["Expected"],
                              original_actual=control["Actual"], candidate_actual=trial.get("Actual"))
            run.is_valid = bool(kernel_ok and app_ok)
            # Keep one final ParEval validation line covering both checks.
            run.stdout = "\n".join(line for line in run.stdout.splitlines()
                                   if not line.startswith("Validation:"))
            run.stdout += (f"\nTeaLeaf: {'PASS' if app_ok else 'FAIL'}"
                           f"  original={control['Actual']} candidate={trial.get('Actual')}\n"
                           f"Validation: {'PASS' if run.is_valid else 'FAIL'}\n")
            if self.display_runs:
                logging.info("%s\n%s", run.stdout, run.stderr)
            runs.append(run)
            if self.early_exit_runs and not run.is_valid:
                break
        return GeneratedTextResult(True, build, runs)
