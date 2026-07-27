import anthropic
import openai
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from parent directory
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

# API Keys
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY")

# ── OpenAI Models ──────────────────────────────────────────────
# openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)

# print("=== OpenAI Models ===")
# openai_models = openai_client.models.list()
# for model in sorted(openai_models.data, key=lambda x: x.id):
#     print(f"  - {model.id}")

# ── Anthropic Models ───────────────────────────────────────────
anthropic_client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)

print("\n=== Anthropic (Claude) Models ===")
claude_models = anthropic_client.models.list()
for model in claude_models.data:
    print(f"  - {model.id}  ({model.display_name})")