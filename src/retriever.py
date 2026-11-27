"""Phase 2: vector-only retrieval. Loads the SQLite embeddings into one NumPy matrix.

Vectors are L2-normalized at ingest time, so cosine similarity == dot product.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from src import config
from src.db import connect, get_meta
from src.embeddings import embed_query


@dataclass
class RetrievedChunk:
    chunk_id: int
    doc_name: str
    page: int
    text: str
    score: float


class VectorRetriever:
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

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def search(self, query: str, k: int = config.TOP_K) -> list[RetrievedChunk]:
        qv = embed_query(query)
        scores = self.matrix @ qv
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [
            RetrievedChunk(
                chunk_id=self.chunk_ids[i],
                doc_name=self.doc_names[i],
                page=self.pages[i],
                text=self.texts[i],
                score=float(scores[i]),
            )
            for i in top
        ]


@lru_cache(maxsize=1)
def get_retriever() -> VectorRetriever:
    return VectorRetriever()


def retrieve(query: str, k: int = config.TOP_K) -> list[RetrievedChunk]:
    return get_retriever().search(query, k)