"""Phase 5 ingestion: layout-aware extraction.

  * Rows are rebuilt from word coordinates, so a table row stays one line:
        | Data Center | $115,186 | $47,525 | 142% |
  * Tables are emitted as atomic markdown chunks (split by rows, header repeated, only if huge).
  * Prose is packed by sentence and prefixed with its Item/Note heading.
  * Every chunk keeps its 1-indexed PDF page number.

Usage:
    python -m src.ingest                          # ingest new/changed PDFs in data/raw/
    python -m src.ingest --force                  # re-ingest everything (needed after chunking changes)
    python -m src.ingest --preview FILE.pdf --page 38   # show the chunks for one page (no API, no DB)
"""
import argparse
import hashlib
import re
import sys
import time
from pathlib import Path

import fitz  # pymupdf

from src import config
from src.db import connect, set_meta, vec_to_blob
from src.embeddings import embed_texts

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

SECTION_RE = re.compile(r"^(Item\s+\d+[A-C]?\.|Note\s+\d+\s*[-\u2013\u2014:])", re.I)
NUMERIC_CELL_RE = re.compile(r"^[\$\(]*\d[\d,]*(?:\.\d+)?[\)%]*$|^[\u2014\u2013-]$")
NOISE_RE = re.compile(r"^(table of contents|\d{1,3})$", re.I)  # running header / bare page numbers


# ----------------------------------------------------------------------------- layout helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def page_lines(page) -> list[list]:
    """Group a page's words into visual lines using their y-coordinates."""
    words = page.get_text("words")  # (x0, y0, x1, y1, text, block, line, word_no)
    words.sort(key=lambda w: (w[1] + w[3]) / 2)
    lines, cur, anchor = [], [], 0.0
    for w in words:
        yc = (w[1] + w[3]) / 2
        if cur and abs(yc - anchor) > config.LINE_Y_TOL:
            lines.append(cur)
            cur = []
        if not cur:
            anchor = yc
        cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def merge_cells(cells: list[str]) -> list[str]:
    """Re-attach '$' to its number and ')' / '%' to the number before it."""
    out: list[str] = []
    for c in cells:
        if out and c in (")", "%", ")%"):
            out[-1] += c
        elif out and out[-1] == "$":
            out[-1] = "$" + c
        else:
            out.append(c)
    return out


def line_cells(words: list) -> list[str]:
    """Split one visual line into cells wherever there is a wide horizontal gap."""
    words = sorted(words, key=lambda w: w[0])
    cells, cur, prev_x1 = [], [words[0][4]], words[0][2]
    for w in words[1:]:
        if w[0] - prev_x1 > config.TABLE_GAP_PT:
            cells.append(" ".join(cur))
            cur = [w[4]]
        else:
            cur.append(w[4])
        prev_x1 = max(prev_x1, w[2])
    cells.append(" ".join(cur))
    return merge_cells(cells)


def is_table_row(cells: list[str]) -> bool:
    if len(cells) >= 3:
        return True
    return len(cells) == 2 and any(NUMERIC_CELL_RE.match(c) for c in cells)


def segment_page(lines: list[list[str]]) -> list[tuple[str, list[list[str]]]]:
    """Split a page into alternating ('text' | 'table', rows) segments."""
    texts = [" ".join(c) for c in lines]
    flag = [is_table_row(c) for c in lines]
    for i in range(1, len(lines) - 1):  # short wrapped label / sub-heading inside a table
        if not flag[i] and flag[i - 1] and flag[i + 1] and len(texts[i]) <= 60 and not texts[i].endswith("."):
            flag[i] = True
    segs: list[tuple[str, list[list[str]]]] = []
    for cells, is_t in zip(lines, flag):
        kind = "table" if is_t else "text"
        if segs and segs[-1][0] == kind:
            segs[-1][1].append(cells)
        else:
            segs.append((kind, [cells]))
    return segs


# ----------------------------------------------------------------------------- tables

def _pad(row: list[str], width: int) -> list[str]:
    if len(row) >= width:
        return row
    gap = [""] * (width - len(row))
    return gap + row if re.search(r"\d", row[0]) else row + gap  # date headers shift right; labels left


def render_table(rows: list[list[str]]) -> str:
    width = max(len(r) for r in rows)
    out = []
    for i, r in enumerate(rows):
        out.append("| " + " | ".join(_pad(r, width)) + " |")
        if i == 0:
            out.append("|" + "---|" * width)
    return "\n".join(out)


def table_chunks(rows: list[list[str]], section: str, caption: str) -> list[str]:
    head = "\n".join(x for x in (f"[{section}]" if section else "", caption) if x)
    parts, cur, size = [], [], 0
    for r in rows:
        rlen = sum(len(c) + 3 for c in r)
        if len(cur) > 1 and size + rlen > config.MAX_TABLE_CHARS:
            parts.append(cur)
            cur, size = rows[:1], sum(len(c) + 3 for c in rows[0])  # repeat the header row
        cur.append(r)
        size += rlen
    parts.append(cur)
    return [(head + "\n" if head else "") + render_table(p) for p in parts]


# ----------------------------------------------------------------------------- prose

def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Fixed-size fallback, only used to split a single oversized sentence."""
    text = text.strip()
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if len(piece) >= config.MIN_CHUNK_CHARS:
            out.append(piece)
        if start + size >= len(text):
            break
    return out


def pack_sentences(text: str, size: int) -> list[str]:
    """Pack whole sentences up to `size` chars, with a one-sentence overlap between chunks."""
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    sents = [p for s in raw if s for p in (chunk_text(s, size, 0) if len(s) > size else [s])]
    chunks, cur, n = [], [], 0
    for s in sents:
        if cur and n + len(s) + 1 > size:
            chunks.append(" ".join(cur))
            cur = cur[-1:]
            n = len(cur[0])
        cur.append(s)
        n += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def split_by_section(lines: list[str], section: str) -> tuple[list[tuple[str, list[str]]], str]:
    groups, cur = [], []
    for ln in lines:
        if SECTION_RE.match(ln):
            if cur:
                groups.append((section, cur))
                cur = []
            section = ln[:90]
        cur.append(ln)
    if cur:
        groups.append((section, cur))
    return groups, section


# ----------------------------------------------------------------------------- main generator

def iter_page_chunks(pdf_path: Path):
    """Yield (page_number_1_indexed, chunk_text), one page at a time to keep RAM low."""
    section = ""
    with fitz.open(pdf_path) as doc:
        for pno, page in enumerate(doc, start=1):
            lines = [line_cells(l) for l in page_lines(page)]
            lines = [c for c in lines if c and not NOISE_RE.match(" ".join(c).strip())]
            caption = ""
            for kind, rows in segment_page(lines):
                if kind == "table" and len(rows) >= 2:
                    for t in table_chunks(rows, section, caption):
                        yield pno, t
                    continue
                text_lines = [" ".join(r) for r in rows]
                groups, section = split_by_section(text_lines, section)
                for sec, tl in groups:
                    for piece in pack_sentences(" ".join(tl), config.CHUNK_SIZE):
                        if len(piece) >= config.MIN_CHUNK_CHARS:
                            yield pno, (f"[{sec}]\n{piece}" if sec else piece)
                caption = text_lines[-1][:200]


def preview(pdf: Path, page: int) -> None:
    n = 0
    for p, text in iter_page_chunks(pdf):
        if p == page:
            n += 1
            print(f"\n--- page {p} | chunk {n} | {len(text)} chars ---\n{text}")
    if n == 0:
        print(f"No chunks produced for page {page} of {pdf.name}.")


# ----------------------------------------------------------------------------- ingestion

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
    ap.add_argument("--preview", type=Path, help="print the chunks for one PDF page and exit")
    ap.add_argument("--page", type=int, default=1, help="page number for --preview (1-indexed)")
    args = ap.parse_args()

    if args.preview:
        preview(args.preview, args.page)
        return

    pdfs = sorted(args.raw_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.raw_dir}. Add your 10-K / earnings PDFs there.")

    conn = connect(args.db)

    existing = conn.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
    current = f"{config.EMBED_MODEL}:{config.EMBED_DIM}"
    if existing and existing[0] != current and not args.force:
        raise SystemExit(
            f"DB was built with '{existing[0]}' but config is '{current}'. "
            "Re-run with --force to rebuild everything."
        )
    set_meta(conn, "embed_model", current)
    set_meta(
        conn, "chunk_config",
        f"layout-aware: text={config.CHUNK_SIZE} chars, table_max={config.MAX_TABLE_CHARS} chars, "
        f"gap={config.TABLE_GAP_PT}pt",
    )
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