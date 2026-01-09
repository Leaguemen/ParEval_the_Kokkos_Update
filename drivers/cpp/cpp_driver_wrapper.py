
""" Wrapper for calling c++ drivers
    author: Daniel Nichols
    date: October 2023
"""
# std imports
import copy
import logging
import os
from os import PathLike
import subprocess
import sys
import tempfile

# local imports
sys.path.append("..")
from drivers.driver_wrapper import DriverWrapper, BuildOutput, RunOutput, GeneratedTextResult
from util import run_command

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

""" Compiler settings """
COMPILER_SETTINGS = {
    "serial": {"CXX": "g++", "CXXFLAGS": "-std=c++20 -O3"},
    "omp": {"CXX": "g++", "CXXFLAGS": "-std=c++20 -O3 -fopenmp"},
    "mpi": {"CXX": "mpicxx", "CXXFLAGS": "-std=c++20 -O3"},
    "mpi+omp": {"CXX": "mpicxx", "CXXFLAGS": "-std=c++20 -O3 -fopenmp"},
    "cuda": {"CXX": "nvcc", "CXXFLAGS": "-std=c++20 --generate-code arch=compute_80,code=sm_80 -O3 -Xcompiler \"-std=c++17 -O3\""},
    "hip": {"CXX": "hipcc", "CXXFLAGS": "-std=c++20 -O3 -Xcompiler \"-std=c++17\" -Xcompiler \"-O3\" -Wno-unused-result"}
}

def build_kokkos(driver_src: PathLike, output_root: PathLike, problem_size: str = "(1<<20)",kokkos_build:str ="openMP"):
    """ Custom steps for the Kokkos programs, since they require cmake """
    print("using kokkos build: ",kokkos_build)
    cwd = os.getcwd()
    
    # 1. Define the Installation Root (where include/ and lib/ live)
    #    This corresponds to: ParEval-uec/tpl/kokkos/build
    if kokkos_build =="CUDA":
        kokkos_install_root = os.path.abspath(os.path.join(cwd, "..", "tpl", "cudaKokkos"))
    else: #fallback to openMP    
        kokkos_install_root = os.path.abspath(os.path.join(cwd, "..", "tpl", "kokkos", "build"))
    # 2. Define the Config Directory (where KokkosConfig.cmake lives)
    #    We search for it to be sure.
    possible_config_dirs = [
        os.path.join(kokkos_install_root, "lib", "cmake", "Kokkos"),
        os.path.join(kokkos_install_root, "lib64", "cmake", "Kokkos"),
        kokkos_install_root 
    ]
    kokkos_config_dir = kokkos_install_root # Fallback
    for p in possible_config_dirs:
        if os.path.exists(os.path.join(p, "KokkosConfig.cmake")):
            kokkos_config_dir = p
            break
    # 3. Patch the CMakeLists.txt to remove hardcoded paths
    #    The original file likely has 'set(Kokkos_DIR ...)' which breaks our logic.
    source_cmake = os.path.join("cpp", "KokkosCMakeLists.txt")
    dest_cmake = os.path.join(output_root, "CMakeLists.txt")
    
    with open(source_cmake, 'r') as f:
        cmake_lines = f.readlines()
        
    with open(dest_cmake, 'w') as f:
        for line in cmake_lines:
            # We filter out lines that try to hardcode Kokkos_DIR inside the file
            if "set(Kokkos_DIR" in line or "set( Kokkos_DIR" in line:
                f.write(f"# Commented out by Python script: {line}")
            else:
                f.write(line)
    # 4. Construct "Shock and Awe" CMake Flags
    #    We provide BOTH the prefix path (standard) and the specific config dir.
    # IMPORTANTE :KokkosCMakeLists.txt : 
    '''
    When CMake sees find_package(Kokkos), 
    it uses the paths provided by Python (-DKokkos_DIR) to read the
    KokkosConfig.cmake file. That file contains the hardcoded lists 
    of includes and libraries.
    '''
    if kokkos_build == "CUDA":
        # A. Compiler: Must use nvcc_wrapper from the cudaKokkos/bin folder
        cxx_compiler = os.path.join(kokkos_install_root, "bin", "nvcc_wrapper")
        
        # B. Compiler Flags: Derived from your successful manual command
        #    -arch=sm_86: Target your RTX A6000
        #    --expt-*: Enable lambdas and relaxed constexpr for C++20
        #    -fopenmp: Required because your build is "Hybrid" (CUDA + OpenMP)
        cxx_flags = "-arch=sm_86 --expt-extended-lambda --expt-relaxed-constexpr -fopenmp"
        
        # C. Linker Flags: Explicitly link the CUDA Driver API (-lcuda)
        #    This fixes the "undefined reference to cuStreamGetCtx" error you faced.
        linker_flags = "-lcuda"
        
    else: 
        # Default to OpenMP (Preserve original behavior)
        cxx_compiler = "g++"
        cxx_flags = ""      
        linker_flags = ""   
    # ----------------------------------------------------------------

    cmake_flags = (
        f"-DCMAKE_PREFIX_PATH={kokkos_install_root} "
        f"-DKokkos_DIR={kokkos_config_dir} "
        f"-DKokkos_ROOT={kokkos_install_root} "
        f"-DDRIVER_PATH={cwd} "
        f"-DDRIVER_SRC_FILE={driver_src} "
        f"-DDRIVER_PROBLEM_SIZE=\"{problem_size}\" "
        f"-DCMAKE_CXX_STANDARD=20 "
        f"-DCMAKE_CXX_COMPILER={cxx_compiler} "      
        f"-DCMAKE_CXX_FLAGS=\"{cxx_flags}\" "         
        f"-DCMAKE_EXE_LINKER_FLAGS=\"{linker_flags}\"" 
    )
    # 5. Run CMake
    cmake_out = run_command(f"cmake -B{output_root} -S{output_root} {cmake_flags}", dry=False)
    
    if cmake_out.returncode != 0:
        print("--- CMake Failed ---")
        print(f"Target Config Dir: {kokkos_config_dir}")
        print(f"Target Prefix: {kokkos_install_root}")
        print(f"StdOut:\n{cmake_out.stdout}")
        print(f"StdErr:\n{cmake_out.stderr}")
        # Debug: Print the generated CMakeLists to see what went wrong
        print(f"--- Content of {dest_cmake} ---")
        with open(dest_cmake, 'r') as f:
            print(f.read())
        return cmake_out
        
    return run_command(f"make -C {output_root}", dry=False)

class CppDriverWrapper(DriverWrapper):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.build_configs = self.build_configs or COMPILER_SETTINGS
        driver_path_object_resolve = DRIVER_MAP[self.parallelism_model]
        if self.kokkos_build == "CUDA":
            print("idi amin")
            driver_path_object_resolve = "BREAKER"
        self.model_driver_file = os.path.join("cpp", "models",driver_path_object_resolve)
        print(self.model_driver_file)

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
        last_line = content.split( "\n" )[-1]
        last_line = "// " + last_line
        new_line = "\n".join( content.split( "\n" )[:-1]) + "\n" + last_line
        return new_line

    def patch_output( self, content: str, output: str ) -> str:
        try:
            # 関数名と中括弧{ が同じ行にあることを期待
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
            driver_src = [b for b in binaries if b.endswith(".cc")][0]
            compile_process = build_kokkos(driver_src=driver_src, output_root=os.path.dirname(output_path), problem_size=problem_size,kokkos_build=kokkos_build)
            if compile_process.returncode == 0:
                print("Kokkos compilation succeeded")
            else:
                print("Kokkos compilation failed")
        else:
            binaries_str = ' '.join(binaries)
            if self.parallelism_model == "mpi+omp":
                macro = "-DUSE_MPI_OMP"
            else:
                macro = f"-DUSE_{self.parallelism_model.upper()}"
            cmd = f"{CXX} {CXXFLAGS} -Icpp -Icpp/models {macro} {binaries_str} -o {output_path}"
            try:
                compile_process = run_command(cmd, timeout=self.build_timeout, dry=self.dry)
            except subprocess.TimeoutExpired as e:
                return BuildOutput(-1, str(e.stdout), f"[Timeout] {str(e.stderr)}")
        return BuildOutput(compile_process.returncode, compile_process.stdout, compile_process.stderr)

    def run(self, executable: PathLike, **run_config) -> RunOutput:
        """ Run the given executable. """
        launch_format = self.launch_configs["format"]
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
        """ Test a single generated output. """
        logging.debug(f"Testing output:\n{output}")
        with tempfile.TemporaryDirectory(dir=self.scratch_dir) as tmpdir:
            # write out the prompt + output
            src_ext = "cuh" if self.parallelism_model in ["cuda", "hip"] else "hpp"
            src_path = os.path.join(tmpdir, f"generated-code.{src_ext}")
            # 関数名と中括弧{ が同じ行にあり，さらに他に空白以外に文字がないことを仮定
            # これが動作しなければSYSTEM_PROMPTを変更し，NO_INLINEを明記するようにする
            output = self.patch_output(prompt, output)
            prompt = self.patch_prompt(prompt)
            write_success = self.write_source(prompt+"\n"+output, src_path)
            logging.debug(f"Wrote source to {src_path}.")

            # compile and run the output
            exec_path = os.path.join(tmpdir, "a.out")
            compiler_kwargs = copy.deepcopy(self.build_configs[self.parallelism_model])
            compiler_kwargs["problem_size"] = problem_size  # for kokkos
            compiler_kwargs["CXXFLAGS"] += f" -I{tmpdir} -DDRIVER_PROBLEM_SIZE=\"{problem_size}\""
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