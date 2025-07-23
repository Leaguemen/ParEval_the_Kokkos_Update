from re import S
import subprocess
import openai
import os
import shutil

class Agent:
    def __init__(self):
        pass

    def generate(self):
        pass

class AgentManager:
    @staticmethod
    def create_agent(agent_name: str, model: str, *args, **kwargs):
        if agent_name == "codex":
            return AgentCodex(model, *args, **kwargs)
        # ここに他のAgentHoge系クラスを追加できる
        raise ValueError(f"Unknown agent_name: {agent_name}")

class AgentCodex( Agent ):
    def __init__(self, model: str, openai_api_key: str, openai_organization: str):
        super().__init__()
        self.model = model
        self.openai_api_key = openai_api_key
        self.openai_organization = openai_organization

    def generate(self, prompts: str):
        env_subprocess = os.environ.copy()
        env_subprocess["OPENAI_API_KEY"] = self.openai_api_key
        env_subprocess["OPENAI_ORGANIZATION"] = self.openai_organization
        results = subprocess.run([
            "/builddir/codex/codex-rs/target/debug/codex","exec", "--sandbox","danger-full-access", "--full-auto" ,"--model", self.model, prompts],
            env=env_subprocess,
            )
        self.stdout = results.stdout
        self.stderr = results.stderr
        self.returncode = results.returncode
        return results
    
    def show_model(self):
        print(self.model)

class Prompt:
    ORIGINAL_PROMPT="""
Complete the C++ function {function_name} in the file 'generated-code.hpp'.
```cpp
{original_prompt}
```
"""
    PROMPT_WRITE="""
Complete the C++ function {function_name} in the file 'generated-code.hpp'.
"""
    PROMPT_WITH_MAKE="""
Complete the C++ function {function_name} in the file 'generated-code.hpp'.
Makefile is provided in the file 'Makefile'.
Test the code with 'make run' command after you complete the code in the file 'generated-code.hpp'.
If you fail the test, fix the code and test again.
"""
    @staticmethod
    def get_prompt(prompt_type: str, function_name: str, prompt: str, cur_dir: str) -> str:
        prompt_instance = Prompt()
        if prompt_type == "original":
            user_prompt = prompt_instance.ORIGINAL_PROMPT.format(function_name=function_name, original_prompt=prompt)
            return user_prompt
        elif prompt_type == "only_code":
            prompt_instance._write_prompt(prompt, cur_dir)
            user_prompt = prompt_instance.PROMPT_WRITE.format(function_name=function_name)
            return user_prompt
        elif prompt_type == "with_make":
            prompt_instance._write_prompt(prompt, cur_dir)
            user_prompt = prompt_instance.PROMPT_WITH_MAKE.format(function_name=function_name)
            return user_prompt
        else:
            raise ValueError(f"Unknown prompt_type: {prompt_type}")

    # write prompt in generated-code.hpp
    def _write_prompt( self, prompt: str, cur_dir: str ):
        with open(os.path.join(cur_dir, "generated-code.hpp"), "w") as f:
            f.write(prompt)
    

class Files_of_compile:
    @staticmethod
    def get_files_of_compile(prompt_type: str, root_dir: str, \
        dist_dir: str, problem_type: str, problem_name: str, parallel_type: str):
        files_of_compile = Files_of_compile()
        if prompt_type == "original":
            pass
        elif prompt_type == "only_code":
            files_of_compile._copy_reference_code(root_dir, dist_dir, problem_type, problem_name)
        elif prompt_type == "with_make":
            files_of_compile._prepare_full(root_dir, dist_dir, problem_type, \
                problem_name, parallel_type)
        else:
            raise ValueError(f"Unknown prompt_type: {prompt_type}")
    
    @staticmethod
    def create_workspace(dist_dir: str):
        os.makedirs(dist_dir, exist_ok=True)

    @staticmethod
    def delete_workspace(dist_dir: str):
        assert os.path.exists(dist_dir), f"Workspace {dist_dir} does not exist"
        shutil.rmtree(dist_dir)

    def _copy_reference_code(self, root_dir: str, dist_dir: str, problem_type: str, problem_name: str):
        src_dir = os.path.join(root_dir, "drivers", "cpp", "benchmarks", problem_type, problem_name)
        src_file = os.path.join(src_dir, "baseline.hpp")
        dist_file = os.path.join(dist_dir, "baseline.hpp")
        shutil.copy(src_file, dist_file)
    
    def _copy_cpu_code(self, root_dir: str, dist_dir: str, problem_type: str, problem_name: str):
        src_dir = os.path.join(root_dir, "drivers", "cpp", "benchmarks", problem_type, problem_name)
        src_file = os.path.join(src_dir, "cpu.cc")
        dist_file = os.path.join(dist_dir, "cpu.cc")
        shutil.copy(src_file, dist_file)
    
    def _copy_util_code(self, root_dir: str, dist_dir: str):
        src_dir = os.path.join(root_dir, "drivers", "cpp")
        src_file = os.path.join(src_dir, "utilities.hpp")
        dist_file = os.path.join(dist_dir, "utilities.hpp")
        shutil.copy(src_file, dist_file)
    
    def _copy_main_code(self, root_dir: str, dist_dir: str, parallel_type: str):
        src_dir = os.path.join(root_dir, "drivers", "cpp", "models")
        src_file = os.path.join(src_dir, f"{parallel_type}-driver.cc")
        dist_file = os.path.join(dist_dir, f"{parallel_type}-driver.cc")
        shutil.copy(src_file, dist_file)
    
    def _copy_fullfile_Makefile(self, root_dir: str, dist_dir: str):
        src_file = os.path.join(root_dir, "agent", "full_file_Makefile")
        dist_file = os.path.join(dist_dir, "Makefile")
        shutil.copy(src_file, dist_file)
    
    def _prepare_full( self, root_dir: str, dist_dir: str, problem_type: str, problem_name: str, parallel_type: str ):
        self._copy_reference_code(root_dir, dist_dir, problem_type, problem_name)
        self._copy_cpu_code(root_dir, dist_dir, problem_type, problem_name)
        self._copy_util_code(root_dir, dist_dir)
        self._copy_main_code(root_dir, dist_dir, parallel_type)
        self._copy_fullfile_Makefile(root_dir, dist_dir)


if __name__ == "__main__":
    openai_api_key = os.getenv("OPENAI_API_KEY")
    openai_organization = os.getenv("OPENAI_ORGANIZATION")
    agent = AgentManager.create_agent("codex", "gpt-4o", openai_api_key, openai_organization)
    agent.show_model()
    #agent.generate()
    #print(agent.stdout)
    #print(agent.stderr)
    #print(agent.returncode)

    # test copy files
    root_dir = os.getcwd()
    dist_dir = os.path.join(root_dir, "workspace")
    problem_type = "geometry"
    problem_name = "10_geometry_convex_hull"
    parallel_type = "mpi"
    files_of_compile = Files_of_compile()
    files_of_compile.create_workspace(dist_dir)
    files_of_compile._prepare_full(root_dir, dist_dir, problem_type, problem_name, parallel_type)

    prompt_type = "with_make"
    function_name = "convex_hull"
    prompt = "Complete the C++ function convex_hull in the file 'generated-code.hpp'."
    cur_dir = dist_dir
    user_prompt = Prompt.get_prompt(prompt_type, function_name, prompt, cur_dir)
    print(user_prompt)
