"""Central configuration. All values can be overridden via .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "rag.db"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "32"))  # Gemini batch limit is 100
EMBED_DELAY_SECONDS = float(os.getenv("EMBED_DELAY_SECONDS", "2"))  # min gap between embed API calls
EMBED_MAX_RETRIES = int(os.getenv("EMBED_MAX_RETRIES", "6"))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))      # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))  # characters
MIN_CHUNK_CHARS = 50  # skip near-empty page fragments