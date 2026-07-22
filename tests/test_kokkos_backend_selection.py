import os
from pathlib import Path
from subprocess import CompletedProcess
import sys
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVER_ROOT = REPO_ROOT / "drivers"
sys.path.insert(0, str(DRIVER_ROOT))

from cpp.cpp_driver_wrapper import (  # noqa: E402
    CppDriverWrapper,
    build_kokkos,
    resolve_kokkos_build,
)


LAUNCH_CONFIGS = {
    "kokkos-openMP": {"format": "{exec_path} {args}", "params": []},
    "kokkos-CUDA": {"format": "{exec_path} {args}", "params": []},
}


class KokkosBackendSelectionTests(unittest.TestCase):
    def test_resolves_distinct_packages_and_drivers(self):
        openmp = resolve_kokkos_build("openMP", DRIVER_ROOT)
        cuda = resolve_kokkos_build("CUDA", DRIVER_ROOT)

        self.assertEqual(openmp["install_root"], REPO_ROOT / "tpl" / "kokkos" / "build")
        self.assertEqual(openmp["model_driver"].name, "kokkos-driver.cc")
        self.assertEqual(openmp["expected_backend"], "OPENMP")

        self.assertEqual(cuda["install_root"], REPO_ROOT / "tpl" / "cudaKokkos")
        self.assertEqual(cuda["compiler"], REPO_ROOT / "tpl" / "cudaKokkos" / "bin" / "nvcc_wrapper")
        self.assertEqual(cuda["model_driver"].name, "kokkos-cuda-driver.cc")
        self.assertEqual(cuda["expected_backend"], "CUDA")

    def test_wrapper_selects_matching_model_driver(self):
        for backend, expected_driver in (
            ("openMP", "cpp/models/kokkos-driver.cc"),
            ("CUDA", "cpp/models/kokkos-cuda-driver.cc"),
        ):
            with self.subTest(backend=backend):
                wrapper = CppDriverWrapper(
                    parallelism_model="kokkos",
                    launch_configs=LAUNCH_CONFIGS,
                    kokkos_build=backend,
                )
                self.assertEqual(wrapper.model_driver_file, expected_driver)

    def test_dry_build_passes_matching_backend_to_cmake(self):
        old_cwd = Path.cwd()
        try:
            os.chdir(DRIVER_ROOT)
            for backend, package_fragment, driver_name, expected_backend in (
                ("openMP", "tpl/kokkos/build", "kokkos-driver.cc", "OPENMP"),
                ("CUDA", "tpl/cudaKokkos", "kokkos-cuda-driver.cc", "CUDA"),
            ):
                with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmpdir:
                    process = CompletedProcess(args=[], returncode=0, stdout="", stderr="")
                    with mock.patch("cpp.cpp_driver_wrapper.run_command", return_value=process) as run:
                        result = build_kokkos(
                            benchmark_src="cpp/benchmarks/example/kokkos.cc",
                            model_driver_src=f"cpp/models/{driver_name}",
                            output_root=tmpdir,
                            kokkos_build=backend,
                            dry=True,
                        )

                    self.assertEqual(result.returncode, 0)
                    configure_command = run.call_args_list[0].args[0]
                    self.assertTrue(any(package_fragment in str(arg) for arg in configure_command))
                    self.assertIn(f"-DKOKKOS_EXPECTED_BACKEND={expected_backend}", configure_command)
                    self.assertIn(
                        f"-DKOKKOS_MODEL_DRIVER_SRC_FILE=cpp/models/{driver_name}",
                        configure_command,
                    )
        finally:
            os.chdir(old_cwd)

    def test_rejects_a_mismatched_model_driver(self):
        old_cwd = Path.cwd()
        try:
            os.chdir(DRIVER_ROOT)
            with tempfile.TemporaryDirectory() as tmpdir:
                result = build_kokkos(
                    benchmark_src="cpp/benchmarks/example/kokkos.cc",
                    model_driver_src="cpp/models/kokkos-driver.cc",
                    output_root=tmpdir,
                    kokkos_build="CUDA",
                    dry=True,
                )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must use model driver", result.stderr)
        finally:
            os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
