"""Build a small CI fixture PDF from the full filing.

Picks the fewest pages that contain every evidence phrase of the smoke questions, then adds
distractor pages (first page mentioning each --distract term, plus evenly spaced filler) so
retrieval still has something to get wrong.

Usage:
    python scripts/make_ci_fixture.py data/raw/<full_filing>.pdf [--extra 6] [--distract AMD,Huang]
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fitz  # noqa: E402

from evals.run_eval import norm, phrase_in  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--extra", type=int, default=6, help="evenly spaced filler pages")
    ap.add_argument("--distract", default="AMD,Huang", help="comma-separated terms; first page of each is added")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "sample")
    args = ap.parse_args()

    qs = json.loads((ROOT / "evals" / "golden_dataset.json").read_text(encoding="utf-8"))["questions"]
    items = [(q["id"], e) for q in qs if q.get("smoke") and q["category"] != "unanswerable" for e in q["evidence"]]

    src = fitz.open(args.pdf)
    raw = [p.get_text("text") for p in src]
    normed = [norm(t) for t in raw]
    covers = [{i for i, (_, e) in enumerate(items) if phrase_in(t, e)} for t in normed]

    # Greedy set cover over evidence items (ties go to the earliest page).
    uncovered, chosen = set(range(len(items))), set()
    while uncovered:
        best = max(range(len(src)), key=lambda p: (len(covers[p] & uncovered), -p))
        gain = covers[best] & uncovered
        if not gain:
            break
        chosen.add(best)
        uncovered -= gain
    evidence_pages = sorted(chosen)

    for term in [t.strip() for t in args.distract.split(",") if t.strip()]:
        for p, text in enumerate(raw):
            if p not in chosen and re.search(rf"\b{re.escape(term)}\b", text):
                chosen.add(p)
                print(f"distractor '{term}': page {p + 1}")
                break

    if args.extra > 0:
        step = max(1, len(src) // (args.extra + 1))
        for p in range(step, len(src), step)[: args.extra]:
            chosen.add(p)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.pdf.stem}_sample.pdf"
    out = fitz.open()
    for p in sorted(chosen):
        out.insert_pdf(src, from_page=p, to_page=p)
    out.save(out_path, garbage=4, deflate=True)

    print(f"evidence pages: {[p + 1 for p in evidence_pages]}")
    print(f"fixture: {len(chosen)} pages -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    if uncovered:
        print("WARNING: evidence not found in the PDF for:")
        for i in sorted(uncovered):
            print(f"  {items[i][0]}: {items[i][1]!r}")
        sys.exit(1)


if __name__ == "__main__":
    main()