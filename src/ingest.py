"""Phase 1 baseline ingestion: PDF -> per-page fixed-size char chunks -> Gemini embeddings -> SQLite.

Usage:
    python -m src.ingest                 # ingest new/changed PDFs in data/raw/
    python -m src.ingest --force         # re-ingest everything
    python -m src.ingest --raw-dir PATH --db PATH
"""
import argparse
import hashlib
import time
from pathlib import Path

import fitz  # pymupdf

from src import config
from src.db import connect, set_meta, vec_to_blob
from src.embeddings import embed_texts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Naive fixed-size character chunking with overlap (deliberately simple baseline)."""
    text = text.strip()
    if not text:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if len(piece) >= config.MIN_CHUNK_CHARS:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


def iter_page_chunks(pdf_path: Path):
    """Yield (page_number_1_indexed, chunk_text) one page at a time to keep RAM low."""
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text")
            for c in chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                yield i + 1, c


def ingest_pdf(conn, pdf_path: Path, force: bool = False) -> tuple[int, int] | None:
    """Returns (num_pages, num_chunks) or None if skipped."""
    doc_name = pdf_path.stem
    digest = sha256_file(pdf_path)

    row = conn.execute(
        "SELECT doc_id, sha256 FROM documents WHERE doc_name = ?", (doc_name,)
    ).fetchone()
    if row and row[1] == digest and not force:
        return None
    if row:
        conn.execute("DELETE FROM documents WHERE doc_id = ?", (row[0],))  # cascades to chunks

    with fitz.open(pdf_path) as d:
        num_pages = d.page_count

    cur = conn.execute(
        "INSERT INTO documents(doc_name, sha256, num_pages) VALUES(?, ?, ?)",
        (doc_name, digest, num_pages),
    )
    doc_id = cur.lastrowid

    buffer: list[tuple[int, str]] = []
    chunk_index = 0
    total = 0

    def flush():
        nonlocal chunk_index, total
        if not buffer:
            return
        vecs = embed_texts([t for _, t in buffer])
        conn.executemany(
            "INSERT INTO chunks(doc_id, doc_name, page, chunk_index, text, embedding) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            [
                (doc_id, doc_name, page, chunk_index + j, text, vec_to_blob(vecs[j]))
                for j, (page, text) in enumerate(buffer)
            ],
        )
        chunk_index += len(buffer)
        total += len(buffer)
        buffer.clear()

    try:
        for page, text in iter_page_chunks(pdf_path):
            buffer.append((page, text))
            if len(buffer) >= config.EMBED_BATCH:
                flush()
                print(f"    {doc_name}: {total} chunks embedded...", end="\r", flush=True)
        flush()
        conn.commit()  # one transaction per document: no half-ingested docs
    except Exception:
        conn.rollback()
        raise

    return num_pages, total


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest PDFs into SQLite with Gemini embeddings.")
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    ap.add_argument("--db", type=Path, default=config.DB_PATH)
    ap.add_argument("--force", action="store_true", help="re-ingest even if unchanged")
    args = ap.parse_args()

    pdfs = sorted(args.raw_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.raw_dir}. Add your 10-K / earnings PDFs there.")

    conn = connect(args.db)

    # Guard against mixing embedding models/dims in one DB.
    existing = conn.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
    current = f"{config.EMBED_MODEL}:{config.EMBED_DIM}"
    if existing and existing[0] != current and not args.force:
        raise SystemExit(
            f"DB was built with '{existing[0]}' but config is '{current}'. "
            "Re-run with --force to rebuild everything."
        )
    set_meta(conn, "embed_model", current)
    set_meta(conn, "chunk_config", f"size={config.CHUNK_SIZE},overlap={config.CHUNK_OVERLAP}")
    conn.commit()

    print(f"Found {len(pdfs)} PDF(s) in {args.raw_dir}")
    t0 = time.time()
    for pdf in pdfs:
        start = time.time()
        result = ingest_pdf(conn, pdf, force=args.force)
        if result is None:
            print(f"  [skip] {pdf.name} (unchanged)")
        else:
            pages, chunks = result
            print(f"  [done] {pdf.name}: {pages} pages -> {chunks} chunks ({time.time() - start:.1f}s)")

    print(f"Finished in {time.time() - t0:.1f}s. DB: {args.db}")
    conn.close()


if __name__ == "__main__":
    main()