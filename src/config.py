"""Central configuration. All values can be overridden via .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

def _path(env: str, default: Path) -> Path:
    """Env-overridable path, resolved relative to the repo root (lets CI point at a fixture)."""
    v = os.getenv(env)
    if not v:
        return default
    p = Path(v)
    return p if p.is_absolute() else ROOT / p

RAW_DIR = _path("RAW_DIR", ROOT / "data" / "raw")
DB_PATH = _path("DB_PATH", ROOT / "data" / "rag.db")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "32"))  # Gemini batch limit is 100
EMBED_DELAY_SECONDS = float(os.getenv("EMBED_DELAY_SECONDS", "2"))  # min gap between embed API calls
EMBED_MAX_RETRIES = int(os.getenv("EMBED_MAX_RETRIES", "6"))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))      # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))  # characters
MIN_CHUNK_CHARS = 50  # skip near-empty page fragments

# --- Phase 2: generation / retrieval ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.0"))  # 0 disables the retrieval-score refusal guard
MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", "600"))

# USD per 1M tokens (override in .env if pricing changes)
PRICE_GROQ_INPUT_PER_M = float(os.getenv("PRICE_GROQ_INPUT_PER_M", "0.59"))
PRICE_GROQ_OUTPUT_PER_M = float(os.getenv("PRICE_GROQ_OUTPUT_PER_M", "0.79"))
PRICE_EMBED_PER_M = float(os.getenv("PRICE_EMBED_PER_M", "0.15"))

# --- Phase 3: eval ---
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")  # "" for non-reasoning models
JUDGE_MODEL = os.getenv("JUDGE_MODEL", GROQ_MODEL)
JUDGE_MAX_TOKENS = int(os.getenv("JUDGE_MAX_TOKENS", "1500"))

# --- Phase 4: hybrid retrieval + rerank ---
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "vector")      # vector | hybrid | hybrid_rerank
HYBRID_CANDIDATES = int(os.getenv("HYBRID_CANDIDATES", "20"))  # per-retriever depth fed into RRF
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))  # fused candidates sent to Cohere
RRF_K = int(os.getenv("RRF_K", "60"))
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")
PRICE_RERANK_PER_SEARCH = float(os.getenv("PRICE_RERANK_PER_SEARCH", "0.002"))  # USD per rerank call

# --- Phase 5: layout-aware chunking (tune via .env if a PDF's layout needs it) ---
TABLE_GAP_PT = float(os.getenv("TABLE_GAP_PT", "12"))     # horizontal gap (pt) that starts a new table cell
LINE_Y_TOL = float(os.getenv("LINE_Y_TOL", "3"))          # vertical tolerance (pt) for "same line"
MAX_TABLE_CHARS = int(os.getenv("MAX_TABLE_CHARS", "4000"))  # larger tables split by rows, header repeated

# --- Phase 6: CI gate ---
GATE_MIN_FAITHFULNESS = float(os.getenv("GATE_MIN_FAITHFULNESS", "0.85"))
GATE_MIN_CONTEXT_RECALL = float(os.getenv("GATE_MIN_CONTEXT_RECALL", "0.80"))

