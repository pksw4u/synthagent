import os

def _load_dotenv(path: str = ".env"):
    """Minimal .env loader with no external dependencies."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip("\"'")
            if not os.environ.get(key):
                os.environ.setdefault(key, val)

_load_dotenv()

# Project root is the directory containing this config file
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# Default Nvidia NIM Model. Can be customized via env
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "meta/llama-3.1-70b-instruct")

# Memory store path on the local filesystem
MEMORY_DIR = os.getenv("MEMORY_DIR", os.path.join(PROJECT_ROOT, "agent_memory"))

# Ensure memory dir exists
os.makedirs(MEMORY_DIR, exist_ok=True)
