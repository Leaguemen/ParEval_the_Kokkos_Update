"""Opt-in runtime regression: KOKKOS_MEMORY_TEST_BACKEND=CUDA or openMP.

The ordinary unit suite skips this test so it does not require a GPU/compiler.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = os.environ.get("KOKKOS_MEMORY_TEST_BACKEND")


@unittest.skipUnless(BACKEND in ("CUDA", "openMP"), "opt-in Kokkos runtime test")
class KokkosMemoryAccessTests(unittest.TestCase):
    def test_book_strings_are_readable_on_execution_space(self):
        self.check_fixture("kokkos_book_titles")

    def test_histogram_accepts_correct_and_rejects_incorrect_output(self):
        self.check_fixture("kokkos_histogram_memory")

    def check_fixture(self, fixture):
        default = "tpl/cudaKokkos" if BACKEND == "CUDA" else "tpl/kokkos/build"
        variable = "PAREVAL_KOKKOS_CUDA_ROOT" if BACKEND == "CUDA" else "PAREVAL_KOKKOS_OPENMP_ROOT"
        install = Path(os.environ.get(variable, ROOT / default)).resolve()
        compiler = str(install / "bin/nvcc_wrapper") if BACKEND == "CUDA" else "g++"
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source / "CMakeLists.txt").write_text(f'''
cmake_minimum_required(VERSION 3.17)
project(BookMemoryRegression LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Kokkos REQUIRED)
add_executable(check "{ROOT}/tests/fixtures/{fixture}/check.cc")
target_compile_definitions(check PRIVATE USE_KOKKOS DRIVER_PROBLEM_SIZE=64)
target_include_directories(check PRIVATE "{ROOT}/drivers/cpp"
    "{ROOT}/tests/fixtures/{fixture}")
target_link_libraries(check Kokkos::kokkos)
''')
            commands = [
                ["cmake", "-S", tmp, "-B", tmp + "/build",
                 f"-DCMAKE_PREFIX_PATH={install}", f"-DCMAKE_CXX_COMPILER={compiler}"],
                ["cmake", "--build", tmp + "/build", "-j2"],
                [tmp + "/build/check"],
            ]
            env = dict(os.environ, OMP_NUM_THREADS="2", OMP_PROC_BIND="false")
            for command in commands:
                result = subprocess.run(command, capture_output=True, text=True,
                                        timeout=120, env=env)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
