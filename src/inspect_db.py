"""Verify the ingestion output.

Usage:
    python -m src.inspect_db                     # stats + self-retrieval sanity check
    python -m src.inspect_db --query "What was total revenue?"   # real semantic search (1 API call)
"""
import argparse
import random
import psutil

import numpy as np

from src import config
from src.db import connect
from src.embeddings import embed_query


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    conn = connect(config.DB_PATH)

    print("== Meta ==")
    for k, v in conn.execute("SELECT key, value FROM meta"):
        print(f"  {k}: {v}")

    print("\n== Documents ==")
    rows = conn.execute(
        "SELECT d.doc_name, d.num_pages, COUNT(c.chunk_id), AVG(LENGTH(c.text)) "
        "FROM documents d LEFT JOIN chunks c ON c.doc_id = d.doc_id "
        "GROUP BY d.doc_id ORDER BY d.doc_name"
    ).fetchall()
    if not rows:
        raise SystemExit("No documents in DB. Run: python -m src.ingest")
    for name, pages, n, avg in rows:
        print(f"  {name}: {pages} pages, {n} chunks, avg {avg:.0f} chars")
    total = sum(r[2] for r in rows)
    print(f"  TOTAL chunks: {total}")

    # Load only ids + embeddings (not text) to keep memory small.
    data = conn.execute("SELECT chunk_id, embedding FROM chunks").fetchall()
    ids = np.array([r[0] for r in data])
    mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in data])
    print(f"\n== Matrix ==\n  shape={mat.shape}, dtype={mat.dtype}, "
          f"size={mat.nbytes / 1e6:.1f} MB, "
          f"mean norm={np.linalg.norm(mat, axis=1).mean():.4f} (expect ~1.0)")

    # Sanity 1: a stored chunk must retrieve itself with score ~1.0
    cid = int(random.choice(ids))
    q = mat[np.where(ids == cid)[0][0]]
    scores = mat @ q
    top = int(ids[int(np.argmax(scores))])
    print(f"\n== Self-retrieval check ==\n  chunk {cid} -> top hit {top} "
          f"(score {scores.max():.4f}) -> {'PASS' if top == cid else 'FAIL'}")

    # Sanity 2 (optional): real query
    if args.query:
        qv = embed_query(args.query)
        scores = mat @ qv
        order = np.argsort(-scores)[: args.top_k]
        print(f"\n== Top {args.top_k} for: {args.query!r} ==")
        for idx in order:
            doc, page, text = conn.execute(
                "SELECT doc_name, page, text FROM chunks WHERE chunk_id = ?", (int(ids[idx]),)
            ).fetchone()
            snippet = " ".join(text.split())[:220]
            print(f"  {scores[idx]:.4f}  [{doc}, p.{page}]  {snippet}...")

        mem = psutil.Process().memory_info()
    mem = psutil.Process().memory_info()
    rss_mb = mem.rss / 1e6
    # peak_wset only exists on Windows; elsewhere report current RSS only
    peak = getattr(mem, "peak_wset", None)
    peak_txt = f", peak {peak / 1e6:.0f} MB" if peak else ""
    print(f"\nProcess memory: current RSS {rss_mb:.0f} MB{peak_txt}")
    conn.close()


if __name__ == "__main__":
    main()