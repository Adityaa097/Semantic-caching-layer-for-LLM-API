import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def env(name, default=""):
    return os.getenv(name) or default


EMBEDDINGS = env("EMBEDDINGS", "demo")
DEFAULT_MODEL = env("DEFAULT_MODEL", "demo")
OPENAI_API_KEY = env("OPENAI_API_KEY")
ANTHROPIC_API_KEY = env("ANTHROPIC_API_KEY")
OLLAMA_URL = env("OLLAMA_URL", "http://localhost:11434").rstrip("/")
APP_PASSWORD = env("APP_PASSWORD")    # empty = no password (local use only)
QDRANT_URL = env("QDRANT_URL")          # empty = embedded, file-based Qdrant
DATA_DIR = Path(env("DATA_DIR", str(ROOT / "data")))
MAX_ENTRIES = int(env("MAX_ENTRIES", "5000"))
THRESHOLDS = {
    "general": float(env("THRESHOLD_GENERAL", "0.92")),
    "classification": float(env("THRESHOLD_CLASSIFICATION", "0.90")),
    "creative": float(env("THRESHOLD_CREATIVE", "0.98")),
}
PRICES = json.loads((ROOT / "prices.json").read_text())


def cost(model, prompt_tokens, completion_tokens):
    price = PRICES.get(model)
    if not price:
        return 0.0
    return (prompt_tokens * price[0] + completion_tokens * price[1]) / 1_000_000
