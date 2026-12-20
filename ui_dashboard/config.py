"""Paths and settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"


def _path(name, default):
    value = os.getenv(name)
    return Path(value).expanduser() if value else default


# Base model used by notebooks 06 and 07.
# Hub id, or a local folder with the downloaded model (then BASE_REVISION is not used).
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
BASE_REVISION = os.getenv("BASE_REVISION", "aa8e72537993ba99e69dfaafa59ed015b17504d1")

# Adapters are not in Git. Put the folder or the Kaggle ZIP here, or set the variable.
ADAPTER_DIR = _path("ADAPTER_DIR", OUTPUT / "adapters")
SFT_ADAPTER = _path("SFT_ADAPTER", ADAPTER_DIR / "exp3_3b_final_adapter")
DPO_ADAPTER = _path("DPO_ADAPTER", ADAPTER_DIR / "dpo_adapter")

# Model loading. MODEL_DTYPE: auto | float16 | bfloat16 | float32
ENABLE_MODELS = os.getenv("ENABLE_MODELS", "true").lower() != "false"
MODEL_DTYPE = os.getenv("MODEL_DTYPE", "auto")
MAX_INPUT_TOKENS = int(os.getenv("MAX_INPUT_TOKENS", "1024"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "128"))

# System used by POST /summarize when the request does not name one.
DEFAULT_SYSTEM = os.getenv("DEFAULT_SYSTEM", "sft")
# If the requested model is not available, answer with Lead-1 instead of an error.
FALLBACK_TO_LEAD = os.getenv("FALLBACK_TO_LEAD", "true").lower() != "false"

HOST = os.getenv("DASHBOARD_HOST", "127.0.0.1")
PORT = int(os.getenv("DASHBOARD_PORT", "8000"))
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:3000")
