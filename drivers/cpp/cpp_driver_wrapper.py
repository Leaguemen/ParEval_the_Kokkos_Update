
""" Wrapper for calling c++ drivers
    author: Daniel Nichols
    date: October 2023
"""
# std imports
import copy
import logging
import os
from os import PathLike
from pathlib import Path
import shutil
import subprocess
import tempfile
from subprocess import CompletedProcess
from typing import Optional

# local imports\
from util import run_command
from driver_wrapper import DriverWrapper, BuildOutput, RunOutput, GeneratedTextResult


""" Map parallelism models to driver files """
DRIVER_MAP = {
    "serial": "serial-driver.o",
    "omp": "omp-driver.o",
    "mpi": "mpi-driver.o",
    "mpi+omp": "mpi-omp-driver.o",
    "kokkos": "kokkos-driver.o",
    "cuda": "cuda-driver.o",
    "hip": "hip-driver.o",
}

KOKKOS_BUILD_CONFIGS = {
    "openMP": {
        "install_path": Path("tpl") / "kokkos" / "build",
        "install_env": "PAREVAL_KOKKOS_OPENMP_ROOT",
        "driver": Path("cpp") / "models" / "kokkos-driver.cc",
        "expected_backend": "OPENMP",
    },
    "CUDA": {
        "install_path": Path("tpl") / "cudaKokkos",
        "install_env": "PAREVAL_KOKKOS_CUDA_ROOT",
        "driver": Path("cpp") / "models" / "kokkos-cuda-driver.cc",
        "expected_backend": "CUDA",
    },
    "Serial": {
        "install_path": Path("tpl") / "kokkos" / "build-serial",
        "install_env": "PAREVAL_KOKKOS_SERIAL_ROOT",
        "driver": Path("cpp") / "models" / "kokkos-serial-driver.cc",
        "expected_backend": "SERIAL",
    },
}

""" Compiler settings """
COMPILER_SETTINGS = {
    "serial": {"CXX": "g++", "CXXFLAGS": "-std=c++20 -O3"},
    "omp": {"CXX": "g++", "CXXFLAGS": "-std=c++20 -O3 -fopenmp"},
    "mpi": {"CXX": "mpicxx", "CXXFLAGS": "-std=c++20 -O3"},
    "mpi+omp": {"CXX": "mpicxx", "CXXFLAGS": "-std=c++20 -O3 -fopenmp"},
    "kokkos": {"CXX": "g++", "CXXFLAGS": "-std=c++20 -O3"},
    "cuda": {"CXX": "nvcc", "CXXFLAGS": "-std=c++20 --generate-code arch=compute_80,code=sm_80 -O3 -Xcompiler \"-std=c++17 -O3\""},
    "hip": {"CXX": "hipcc", "CXXFLAGS": "-std=c++20 -O3 -Xcompiler \"-std=c++17\" -Xcompiler \"-O3\" -Wno-unused-result"}
}



def _failed_process(message: str) -> CompletedProcess:
    return CompletedProcess(args=[], returncode=1, stdout="", stderr=message)


def _find_kokkos_config(install_root: Path) -> Optional[Path]:
    candidates = (
        install_root / "lib" / "cmake" / "Kokkos",
        install_root / "lib64" / "cmake" / "Kokkos",
        install_root,
    )
    return next((path for path in candidates if (path / "KokkosConfig.cmake").is_file()), None)


def resolve_kokkos_build(kokkos_build: str, driver_root: Path) -> dict:
    """Resolve the package, compiler, and model driver for one Kokkos backend."""
    if kokkos_build not in KOKKOS_BUILD_CONFIGS:
        choices = ", ".join(KOKKOS_BUILD_CONFIGS)
        raise ValueError(f"Unknown Kokkos build '{kokkos_build}'; expected one of: {choices}")

    config = KOKKOS_BUILD_CONFIGS[kokkos_build].copy()
    repo_root = driver_root.parent
    configured_root = os.environ.get(config["install_env"])
    install_root = Path(configured_root).expanduser() if configured_root else repo_root / config["install_path"]
    install_root = install_root.resolve()

    config["install_root"] = install_root
    config["model_driver"] = (driver_root / config["driver"]).resolve()
    config["compiler"] = install_root / "bin" / "nvcc_wrapper" if kokkos_build == "CUDA" else Path(shutil.which("g++") or "g++")
    return config


def build_kokkos(
    benchmark_src: PathLike,
    model_driver_src: PathLike,
    output_root: PathLike,
    problem_size: str = "(1<<20)",
    kokkos_build: str = "openMP",
    timeout: Optional[int] = None,
    dry: bool = False,
) -> CompletedProcess:
    """Configure and build a Kokkos benchmark with the requested backend."""
    driver_root = Path.cwd().resolve()
    output_root = Path(output_root).resolve()
    config = resolve_kokkos_build(kokkos_build, driver_root)
    install_root = config["install_root"]
    compiler = config["compiler"]
    selected_model_driver = (driver_root / model_driver_src).resolve()

    if selected_model_driver != config["model_driver"]:
        return _failed_process(
            f"Kokkos {kokkos_build} must use model driver '{config['model_driver']}', "
            f"not '{selected_model_driver}'."
        )

    if not dry:
        if not install_root.is_dir():
            hint = " Initialize the tpl/kokkos submodule and build it first." if kokkos_build == "openMP" else ""
            return _failed_process(
                f"{kokkos_build} Kokkos installation not found at '{install_root}'.{hint} "
                f"Override it with {config['install_env']}."
            )
        kokkos_config_dir = _find_kokkos_config(install_root)
        if kokkos_config_dir is None:
            return _failed_process(
                f"KokkosConfig.cmake not found below '{install_root}'. "
                f"Provide an installed Kokkos tree through {config['install_env']}."
            )
        if not compiler.is_file() or not os.access(compiler, os.X_OK):
            return _failed_process(f"Kokkos compiler is missing or not executable: '{compiler}'.")
        if kokkos_build == "CUDA":
            cuda_root = os.environ.get("CUDA_ROOT")
            nvcc = Path(cuda_root) / "bin" / "nvcc" if cuda_root else Path(shutil.which("nvcc") or "nvcc")
            if not nvcc.is_file() or not os.access(nvcc, os.X_OK):
                return _failed_process(
                    "nvcc was not found. Add it to PATH or set CUDA_ROOT before using --kokkos-build CUDA."
                )
    else:
        kokkos_config_dir = install_root / "lib" / "cmake" / "Kokkos"

    source_cmake = driver_root / "cpp" / "KokkosCMakeLists.txt"
    dest_cmake = output_root / "CMakeLists.txt"
    shutil.copyfile(source_cmake, dest_cmake)

    cmake_command = [
        "cmake",
        f"-B{output_root}",
        f"-S{output_root}",
        f"-DCMAKE_PREFIX_PATH={install_root}",
        f"-DKokkos_DIR={kokkos_config_dir}",
        f"-DDRIVER_PATH={driver_root}",
        f"-DDRIVER_SRC_FILE={benchmark_src}",
        f"-DKOKKOS_MODEL_DRIVER_SRC_FILE={model_driver_src}",
        f"-DKOKKOS_EXPECTED_BACKEND={config['expected_backend']}",
        f"-DDRIVER_PROBLEM_SIZE={problem_size}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_STANDARD=20",
        "-DCMAKE_CXX_EXTENSIONS=OFF",
        f"-DCMAKE_CXX_COMPILER={compiler}",
    ]
    cmake_out = run_command(cmake_command, timeout=timeout, dry=dry)
    if cmake_out.returncode != 0:
        return cmake_out

    build_out = run_command(["cmake", "--build", output_root], timeout=timeout, dry=dry)
    return CompletedProcess(
        args=build_out.args,
        returncode=build_out.returncode,
        stdout=cmake_out.stdout + build_out.stdout,
        stderr=cmake_out.stderr + build_out.stderr,
    )

class CppDriverWrapper(DriverWrapper):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.build_configs = self.build_configs or COMPILER_SETTINGS
        if self.parallelism_model == "kokkos":
            driver_path = KOKKOS_BUILD_CONFIGS[self.kokkos_build]["driver"]
        else:
            driver_path = Path("cpp") / "models" / DRIVER_MAP[self.parallelism_model]
        self.model_driver_file = os.fspath(driver_path)

    def write_source(self, content: str, fpath: PathLike) -> bool:
        """ Write the given c++ source to the given file. """
        with open(fpath, "w") as fp:
            fp.write(content)
        return True

    def patch_prompt(self, content: str) -> str:
        """ Add NO_INLINE to the given source code. """
        # the last line of content should be: return_type function_name(args) {
        # we want to add NO_INLINE after the return_type
        #parts = content.split("\n")[-1].split(" ")
        #assert len(parts) > 1, f"Could not parse return type from {parts}"
        #parts.insert(1, "NO_INLINE")
        #return "\n".join(content.split("\n")[:-1] + [" ".join(parts)])
        # Prompt files normally end at the opening function declaration, but a
        # trailing newline must not turn the declaration into an empty line.
        content = content.rstrip()
        last_line = content.split( "\n" )[-1]
        last_line = "// " + last_line
        new_line = "\n".join( content.split( "\n" )[:-1]) + "\n" + last_line
        return new_line

    def patch_output( self, content: str, output: str ) -> str:
        try:
            # 関数名と中括弧{ が同じ行にあることを期待
            content = content.rstrip()
            last_line = content.split( "\n" )[-1]
            last_line_removed_space = last_line.replace( " ", "" )
            last_line_removed_space = last_line_removed_space.replace( "\t", "" )
            parts = content.split("\n")[-1].split(" ")
            assert len(parts) > 1, f"Could not parse return type from {parts}, content:\n{content}"
            parts.insert(1, "NO_INLINE")
            no_inlined_function_name = " ".join(parts)

            called_flag = False
            output_lines = output.split( "\n" )
            for i in range( len( output_lines ) ):
                cur_line = output_lines[i]
                cur_line = cur_line.replace( " ", "" )
                if last_line_removed_space in cur_line:
                    output_lines[i] = no_inlined_function_name
                    called_flag = True
                    break
            assert called_flag, f"NO_INLINE の処理に失敗, lastline:\n{last_line}\n関数:\n{no_inlined_function_name}\n出力:\n{output}"
            no_inline_output = "\n".join( output_lines )
            return no_inline_output
        except:
            # この場合，指定された関数フォーマットから書き換わっている．
            return output

    #def patch_prompt(self, content: str) -> str:
    #    """ Add NO_INLINE to the given source code. """
    #    # the last line of content should be: return_type function_name(args) {
    #    # we want to add NO_INLINE after the return_type
    #    parts = content.split("\n")[-1].split(" ")
    #    assert len(parts) > 1, f"Could not parse return type from {parts}"
    #    parts.insert(1, "NO_INLINE")
    #    return "\n".join(content.split("\n")[:-1] + [" ".join(parts)])

    def compile(
        self, 
        *binaries: PathLike, 
        output_path: PathLike = "a.out", 
        CXX: str = "g++", 
        CXXFLAGS: str = "-std=c++17 -O3",
        problem_size: str = "(1<<20)",
        kokkos_build: str = "openMP"
    ) -> BuildOutput:
        """ Compile the given binaries into a single executable. """
        if self.parallelism_model == "kokkos":
            if len(binaries) != 2:
                return BuildOutput(1, "", f"Expected model driver and benchmark source, got: {binaries}")
            model_driver_src, benchmark_src = binaries
            try:
                compile_process = build_kokkos(
                    benchmark_src=benchmark_src,
                    model_driver_src=model_driver_src,
                    output_root=os.path.dirname(output_path),
                    problem_size=problem_size,
                    kokkos_build=kokkos_build,
                    timeout=self.build_timeout,
                    dry=self.dry,
                )
            except subprocess.TimeoutExpired as e:
                return BuildOutput(-1, str(e.stdout), f"[Timeout] {str(e.stderr)}")
        else:
            binaries_str = ' '.join(binaries)
            if self.parallelism_model == "mpi+omp":
                macro = "-DUSE_MPI_OMP"
            else:
                macro = f"-DUSE_{self.parallelism_model.upper()}"
            cmd = f"{CXX} {CXXFLAGS} -Icpp -Icpp/models {macro} {binaries_str} -o {output_path}"
            try:
                """ 
                suppose that:
                    Current directory: drivers/
                    Generated header:  /tmp/example123/generated-code.hpp
                
                an example run command would look something like:
                
                g++ \
                    -std=c++20 -O3 -fopenmp \
                    -DUSE_KOKKOS \
                    '-DDRIVER_PROBLEM_SIZE=(1<<20)' \
                    -Icpp \
                    -Icpp/models \
                    -I/tmp/example123 \
                    cpp/models/kokkos-driver.cc \
                    cpp/benchmarks/dense_la/03_dense_la_axpy/kokkos.cc \
                    -o /tmp/example123/a.out \
                
                Use -I<directory> to tell g++ where to search for headers
                """
                compile_process = run_command(cmd, timeout=self.build_timeout, dry=self.dry)
            except subprocess.TimeoutExpired as e:
                return BuildOutput(-1, str(e.stdout), f"[Timeout] {str(e.stderr)}")
        return BuildOutput(compile_process.returncode, compile_process.stdout, compile_process.stderr)

    def run(self, executable: PathLike, **run_config) -> RunOutput:
        """ Run the given executable. """
        launch_format = self.launch_configs["format"] # in the launch config (a dictionary)
        launch_cmd = launch_format.format(exec_path=executable, args="", **run_config).strip()
        try:
            # Added flush=True to ensure logs appear immediately in case of crash
            print(f"Executing: {launch_cmd}") 
            run_process = run_command(launch_cmd, timeout=self.run_timeout, dry=self.dry)
        except subprocess.TimeoutExpired as e:
            # linuxのTLE 124に合わせる
            return RunOutput(124, str(e.stdout), f"[Timeout] {str(e.stderr)}", config=run_config)
        except UnicodeDecodeError as e:
            logging.warning(f"UnicodeDecodeError: {str(e)}\nRunnning command: {launch_cmd}")
            return RunOutput(-1, "", f"UnicodeDecodeError: {str(e)}", config=run_config)  
        return RunOutput(run_process.returncode, run_process.stdout, run_process.stderr, config=run_config)

    def test_single_output(self, prompt: str, output: str, test_driver_file: PathLike, problem_size: str,kokkos_build:str = "openMP") -> GeneratedTextResult:
        """ Test a single generated output.
        - output parameter is generated code
        - src path is the path where the full generated code now resides in (in hpp for Kokkos) 
        """
        logging.debug(f"Testing output:\n{output}")
        with tempfile.TemporaryDirectory(dir=self.scratch_dir) as tmpdir:
            # write out the prompt + output
            src_ext = "cuh" if self.parallelism_model in ["cuda", "hip"] else "hpp"
            src_path = os.path.join(tmpdir, f"generated-code.{src_ext}")
            output = self.patch_output(prompt, output)
            prompt = self.patch_prompt(prompt)
            write_success = self.write_source(prompt+"\n"+output, src_path)
            logging.debug(f"Wrote source to {src_path}.")

            # compile and run the output
            exec_path = os.path.join(tmpdir, "a.out")
            compiler_kwargs = copy.deepcopy(self.build_configs[self.parallelism_model])
            compiler_kwargs["problem_size"] = problem_size  # for kokkos
            compiler_kwargs["CXXFLAGS"] += f" -I{tmpdir} -DDRIVER_PROBLEM_SIZE=\"{problem_size}\""
            """
            Compilation actually takes 4 files and combine to 1 executable:
            - The driver: model_driver_file --> driver programUse -I<directory> to tell g++ where to search for headers for a given backend model (e.g. Kokkos) supplies the main function to run the benchmark (e.g. cpp/models/kokkos-driver.cc)
            - The benchmark harness: test_driver_file --> benchmark harness, includes to both the baseline (correct result) and generated code is here (e.g. cpp/benchmarks/dense_la/03_dense_la_axpy/kokkos.cc)
            - The generated code file: src_path is not passed in directly but is included in the benchmark harness
            - The baseline code file: its in the same directory as the benchmark harness, also included in the benchmark harness, contains functions that gives the correct result
            """
            build_result = self.compile(self.model_driver_file, test_driver_file, output_path=exec_path, **compiler_kwargs,kokkos_build=kokkos_build)
            logging.debug(f"Build result: {build_result}")
            if self.display_build_errors and build_result.stderr and not build_result.did_build:
                logging.debug(build_result.stderr)
            
            # run the code
            configs = self.launch_configs["params"]
            if build_result.did_build:
                run_results = []
                for c in configs:
                    run_result = self.run(exec_path, **c)
                    run_results.append(run_result)
                    if self.display_runs:
                        logging.debug(run_result.stderr)
                        logging.debug(run_result.stdout)
                    #CUDA code went here
                    if self.early_exit_runs and (run_result.exit_code != 0 or not run_result.is_valid):
                        break
            else:
                run_results = None
            logging.debug(f"Run result: {run_results}")
            if run_results:
                for run_result in run_results:
                    if run_result.exit_code != 0:
                        logging.debug(f"Ouputs:\n\tstdout: {run_result.stdout}\n\tstderr: {run_result.stderr}")
        
        return GeneratedTextResult(write_success, build_result, run_results)
