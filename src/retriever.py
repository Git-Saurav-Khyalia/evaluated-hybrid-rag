"""Phase 4: three retrieval modes over the same SQLite corpus.

  vector         cosine similarity over Gemini embeddings (Phase 2 baseline)
  hybrid         BM25 + vector, merged with Reciprocal Rank Fusion (RRF)
  hybrid_rerank  hybrid candidates re-scored by Cohere rerank-v3.5
"""
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from src import config
from src.db import connect, get_meta
from src.embeddings import embed_query
from src.query import normalize_query

MODES = ("vector", "hybrid", "hybrid_rerank")

RERANK_URL = "https://api.cohere.com/v2/rerank"
RERANK_BACKOFF = (10, 30, 60)  # seconds on 429 / 5xx; honors Retry-After if longer


@dataclass
class RetrievedChunk:
    chunk_id: int
    doc_name: str
    page: int
    text: str
    score: float  # score of the FINAL stage for the active mode (cosine / RRF / rerank relevance)
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


# --------------------------------------------------------------------------- BM25 tokenizer

_STOP = frozenset(
    "a an and are as at be by did do does for from how in is it its of on or that the this to was "
    "were what when which who with".split()
)
# Keeps financial numbers intact: "130,497", "2.94", "75.0%" are single tokens.
_TOKEN_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?%?|[a-z]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


# --------------------------------------------------------------------------- helpers

def _top(scores: np.ndarray, n: int) -> list[int]:
    n = min(n, len(scores))
    idx = np.argpartition(-scores, n - 1)[:n]
    return idx[np.argsort(-scores[idx])].tolist()


def rrf(rankings: list[list[int]], k: int = config.RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank), rank is 1-based."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


def cohere_rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """Returns [(index_into_documents, relevance_score), ...] sorted best-first."""
    if not config.COHERE_API_KEY:
        raise RuntimeError("COHERE_API_KEY is not set. Add it to your .env file.")
    headers = {
        "Authorization": f"Bearer {config.COHERE_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    body = {
        "model": config.COHERE_RERANK_MODEL,
        "query": query,
        "documents": documents,
        "top_n": min(top_n, len(documents)),
    }
    last_err = None
    for attempt in range(len(RERANK_BACKOFF) + 1):
        delay = None
        try:
            resp = httpx.post(RERANK_URL, headers=headers, json=body, timeout=30)
        except httpx.HTTPError as e:
            last_err = e
            delay = RERANK_BACKOFF[min(attempt, len(RERANK_BACKOFF) - 1)]
        else:
            if resp.status_code == 200:
                return [(r["index"], float(r["relevance_score"])) for r in resp.json()["results"]]
            if resp.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Cohere rerank error {resp.status_code}: {resp.text[:500]}")
            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            delay = RERANK_BACKOFF[min(attempt, len(RERANK_BACKOFF) - 1)]
            try:
                delay = max(delay, float(resp.headers.get("retry-after", "")))
            except ValueError:
                pass
        if attempt < len(RERANK_BACKOFF):
            time.sleep(delay)
    raise RuntimeError(f"Cohere rerank failed after retries: {last_err}")


def retrieval_cost_usd(mode: str) -> float:
    return config.PRICE_RERANK_PER_SEARCH if mode == "hybrid_rerank" else 0.0


# --------------------------------------------------------------------------- retriever

class Retriever:
    def __init__(self, db_path: Path = config.DB_PATH):
        conn = connect(db_path)
        stored = get_meta(conn, "embed_model")
        current = f"{config.EMBED_MODEL}:{config.EMBED_DIM}"
        if stored and stored != current:
            raise RuntimeError(
                f"DB was built with '{stored}' but config is '{current}'. "
                "Query and document embeddings must come from the same model."
            )
        rows = conn.execute(
            "SELECT chunk_id, doc_name, page, text, embedding FROM chunks ORDER BY chunk_id"
        ).fetchall()
        conn.close()
        if not rows:
            raise RuntimeError("No chunks in the DB. Run: python -m src.ingest")

        self.chunk_ids = [r[0] for r in rows]
        self.doc_names = [r[1] for r in rows]
        self.pages = [r[2] for r in rows]
        self.texts = [r[3] for r in rows]
        self.matrix = np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])  # in-memory, rebuilt at startup

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def _chunk(self, i: int, score: float, vec_scores: np.ndarray, **extra) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=self.chunk_ids[i],
            doc_name=self.doc_names[i],
            page=self.pages[i],
            text=self.texts[i],
            score=float(score),
            vector_score=float(vec_scores[i]),
            **extra,
        )

    def search(self, query: str, k: int = config.TOP_K, mode: str = config.RETRIEVAL_MODE):
        if mode not in MODES:
            raise ValueError(f"Unknown retrieval mode {mode!r}; choose from {MODES}")

        vec_scores = self.matrix @ embed_query(query)

        if mode == "vector":
            return [self._chunk(i, vec_scores[i], vec_scores) for i in _top(vec_scores, k)]

        n = max(config.HYBRID_CANDIDATES, k)
        vec_rank = _top(vec_scores, n)
        bm_scores = self.bm25.get_scores(tokenize(query))
        bm_rank = [i for i in _top(bm_scores, n) if bm_scores[i] > 0]  # drop zero-overlap docs
        fused = rrf([vec_rank, bm_rank])
        order = sorted(fused, key=fused.get, reverse=True)

        if mode == "hybrid":
            return [
                self._chunk(i, fused[i], vec_scores, bm25_score=float(bm_scores[i]), rrf_score=fused[i])
                for i in order[:k]
            ]

        # hybrid_rerank
        pool = order[: max(config.RERANK_CANDIDATES, k)]
        ranked = cohere_rerank(query, [self.texts[i] for i in pool], top_n=k)
        return [
            self._chunk(
                pool[idx], rel, vec_scores,
                bm25_score=float(bm_scores[pool[idx]]), rrf_score=fused[pool[idx]], rerank_score=rel,
            )
            for idx, rel in ranked
        ]


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()


def retrieve(query: str, k: int = config.TOP_K, mode: str = config.RETRIEVAL_MODE) -> list[RetrievedChunk]:
    return get_retriever().search(normalize_query(query), k, mode)