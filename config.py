"""
config.py — VittMitra AI
========================
Central configuration module. Reads all environment variables via python-dotenv
and exposes typed constants consumed by both agent.py and ingest.py.

Design principle: NO business logic lives here — only settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root (safe no-op if file is absent in production)
load_dotenv()


# ── IBM watsonx.ai ─────────────────────────────────────────────────────────────

WATSONX_API_KEY: str = os.getenv("WATSONX_API_KEY", "")
WATSONX_PROJECT_ID: str = os.getenv("WATSONX_PROJECT_ID", "")
WATSONX_URL: str = os.getenv(
    "WATSONX_URL", "https://au-syd.ml.cloud.ibm.com"
)
# Suggested change: Use a general instruct/chat model instead of a code-specific one
GRANITE_MODEL_ID: str = os.getenv(
    "GRANITE_MODEL_ID", "ibm/granite-3-8b-instruct" 
)


# ── Paths ──────────────────────────────────────────────────────────────────────

# Root of the project (the directory that contains this file)
PROJECT_ROOT: Path = Path(__file__).parent.resolve()

# Where FAISS persists its index after ingest.py runs
VECTOR_STORE_PATH: Path = Path(
    os.getenv("VECTOR_STORE_PATH", str(PROJECT_ROOT / "vector_store"))
)

# Source documents for ingestion
DATA_DIR: Path = Path(
    os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))
)


# ── LangChain / RAG Hyper-parameters ──────────────────────────────────────────

# Chunk size (characters) and overlap for RecursiveCharacterTextSplitter
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 120

# How many FAISS chunks to retrieve per user query
RETRIEVER_TOP_K: int = 5

# How many past conversation turns (user + assistant pairs) to include in prompt
# Keep low to stay within the model's context window (each turn ~200 tokens)
MEMORY_WINDOW: int = 6

# Embedding model — runs fully locally on CPU, no external API needed
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"


# ── IBM Granite LLM Parameters ─────────────────────────────────────────────────

GRANITE_PARAMS: dict = {
    "decoding_method": "greedy",
    "max_new_tokens": 800,
    "min_new_tokens": 30,
    "temperature": 0.3,          # Low temp → factual, deterministic answers
    "repetition_penalty": 1.10,
}


# ── Supported Languages ────────────────────────────────────────────────────────

# Maps display name → ISO-639-1 language code (used by deep-translator)
SUPPORTED_LANGUAGES: dict[str, str] = {
    "English": "en",
    "Hindi (हिन्दी)": "hi",
    "Tamil (தமிழ்)": "ta",
    "Telugu (తెలుగు)": "te",
    "Bengali (বাংলা)": "bn",
    "Marathi (मराठी)": "mr",
    "Kannada (ಕನ್ನಡ)": "kn",
    "Gujarati (ગુજરાતી)": "gu",
    "Malayalam (മലയാളം)": "ml",
    "Odia (ଓଡ଼ିଆ)": "or",
}

# Default language shown when the app first loads
DEFAULT_LANGUAGE: str = "English"


# ── Safety ────────────────────────────────────────────────────────────────────

def validate_config() -> list[str]:
    """
    Returns a list of human-readable error strings for any missing mandatory
    configuration values.  Call this at startup before invoking any IBM API.
    """
    errors: list[str] = []
    if not WATSONX_API_KEY:
        errors.append("WATSONX_API_KEY is not set in .env")
    if not WATSONX_PROJECT_ID:
        errors.append("WATSONX_PROJECT_ID is not set in .env")
    if not GRANITE_MODEL_ID:
        errors.append("GRANITE_MODEL_ID is not set in .env")
    return errors