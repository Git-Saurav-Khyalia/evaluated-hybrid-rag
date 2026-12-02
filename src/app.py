"""Phase 2: FastAPI service.

Run:  python -m uvicorn src.app:app --port 8000
Docs: http://127.0.0.1:8000/docs
"""
from typing import Literal
from contextlib import asynccontextmanager

import psutil
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import config
from src.generator import rag_answer
from src.retriever import get_retriever


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)
    mode: Literal["vector", "hybrid", "hybrid_rerank"] = config.RETRIEVAL_MODE

class Citation(BaseModel):
    doc_name: str
    page: int
    in_context: bool  # True if this citation matches a chunk that was actually retrieved


class RetrievedInfo(BaseModel):
    doc_name: str
    page: int
    score: float


class QueryResponse(BaseModel):
    mode: str
    answer: str
    citations: list[Citation]
    refused: bool
    latency_ms: float
    estimated_cost_usd: float
    retrieved: list[RetrievedInfo]


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_retriever()  # load embeddings once at startup; fails fast if the DB is empty
    yield


app = FastAPI(title="Evaluated Hybrid-RAG", version="0.2.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks": len(get_retriever()),
        "rss_mb": round(psutil.Process().memory_info().rss / 1e6, 1),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    # Plain `def` (not async): FastAPI runs it in a threadpool, so blocking httpx calls are fine.
    try:
        r = rag_answer(req.question, req.top_k, req.mode)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return QueryResponse(
        mode=r["mode"],
        answer=r["answer"],
        citations=r["citations"],
        refused=r["refused"],
        latency_ms=r["latency_ms"],
        estimated_cost_usd=r["estimated_cost_usd"],
        retrieved=[
            RetrievedInfo(doc_name=c.doc_name, page=c.page, score=round(c.score, 4))
            for c in r["contexts"]
        ],
    )