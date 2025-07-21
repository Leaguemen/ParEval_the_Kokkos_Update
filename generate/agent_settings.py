from re import S
import subprocess
import openai
import os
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
    @staticmethod
    def get_prompt(prompt_type: str, function_name: str, prompt: str) -> str:
        prompt_instance = Prompt()
        if prompt_type == "original":
            return prompt_instance.original_prompt(function_name, prompt)
        elif prompt_type == "only_code":
            return prompt_instance.only_code(function_name, prompt)
        else:
            raise ValueError(f"Unknown prompt_type: {prompt_type}")

    def original_prompt(self, function_name: str, prompt: str) -> str:
        prompt =f"""
Complete the C++ function {function_name}.
```cpp
{prompt}
```
"""
        return prompt

    def only_code(self, function_name: str, prompt: str) -> str:
        if not os.path.exists("workspace"):
            raise FileNotFoundError("workspace directory not found, cd was executed?")
        with open(os.path.join("workspace", "generate-code.hpp"), "w") as f:
            f.write( prompt )
        prompt = f"""
Complete the C++ function {function_name} in the file 'generate-code.hpp'.
"""
        return prompt
    
    def self_test(self, function_name: str):
        pass

    def with_serial_code(self,function_name: str, serial_code: str):
        pass

if __name__ == "__main__":
    openai_api_key = os.getenv("OPENAI_API_KEY")
    openai_organization = os.getenv("OPENAI_ORGANIZATION")
    agent = AgentManager.create_agent("codex", "gpt-4o", openai_api_key, openai_organization)
    agent.show_model()
    #agent.generate()
    #print(agent.stdout)
    #print(agent.stderr)
    #print(agent.returncode)
