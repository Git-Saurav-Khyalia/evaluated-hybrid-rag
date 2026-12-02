"""Compare two eval reports (before vs after) and print a README-ready markdown table.

Usage:
    python evals/compare.py evals/results/baseline_X.json evals/results/hybrid_rerank_Y.json
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import median

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROWS = [  # (label, metrics key, higher_is_better)
    ("Context Recall", "context_recall", True),
    ("Faithfulness", "faithfulness", True),
    ("Citation Accuracy", "citation_accuracy", True),
    ("Answer Correctness", "answer_correctness", True),
    ("Refusal Accuracy", "refusal_accuracy", True),
    ("False Refusal Rate", "false_refusal_rate", False),
    ("p50 Latency (ms)", "latency_ms_p50", False),
    ("p95 Latency (ms)", "latency_ms_p95", False),
    ("Cost / 1,000 queries ($)", "estimated_cost_per_1000_queries_usd", False),
]
FLAGS = ("context_recall", "answer_correct", "citation_ok", "refusal_correct")


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fnum(v) -> str:
    if v is None:
        return "n/a"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3f}"


def delta(a, b, higher_is_better: bool) -> tuple[str, str]:
    if a is None or b is None:
        return "n/a", ""
    d = b - a
    if abs(d) < 1e-9:
        return "0", "same"
    better = (d > 0) == higher_is_better
    return (f"{d:+,.0f}" if abs(d) >= 100 else f"{d:+.3f}"), ("better" if better else "worse")


def separation(rep: dict) -> str:
    """Top-1 retrieval score for answerable vs unanswerable questions (to calibrate MIN_SCORE)."""
    ans = [r["retrieved"][0]["score"] for r in rep["questions"] if r["answerable"] and r["retrieved"]]
    un = {r["id"]: r["retrieved"][0]["score"] for r in rep["questions"] if not r["answerable"] and r["retrieved"]}
    if not ans or not un:
        return "n/a"
    gap = "clean gap" if max(un.values()) < min(ans) else "OVERLAP (a threshold alone can't separate them)"
    return (f"answerable top-1 min={min(ans):.3f} median={median(ans):.3f} | "
            f"unanswerable top-1 max={max(un.values()):.3f} -> {gap}\n"
            f"      unanswerable top-1 scores: " + ", ".join(f"{k}={v:.3f}" for k, v in un.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    args = ap.parse_args()
    a, b = load(args.before), load(args.after)
    ma, mb = a["metrics"], b["metrics"]

    for name, rep in (("Before", a), ("After ", b)):
        m = rep["meta"]
        print(f"{name}: {m['label']}  mode={m.get('retrieval_mode', 'vector')}  "
              f"retrieval_only={m.get('retrieval_only', False)}  {m['timestamp']}")

    print("\n| Metric | Before | After | Delta | |")
    print("|---|---:|---:|---:|---|")
    for label, key, hi in ROWS:
        d, verdict = delta(ma.get(key), mb.get(key), hi)
        print(f"| {label} | {fnum(ma.get(key))} | {fnum(mb.get(key))} | {d} | {verdict} |")

    print("\nBy category:")
    print("| Category | Recall before | Recall after | Correct before | Correct after |")
    print("|---|---:|---:|---:|---:|")
    for cat in sorted(set(a["by_category"]) | set(b["by_category"])):
        ca, cb = a["by_category"].get(cat, {}), b["by_category"].get(cat, {})
        print(f"| {cat} | {fnum(ca.get('context_recall'))} | {fnum(cb.get('context_recall'))} | "
              f"{fnum(ca.get('answer_correctness'))} | {fnum(cb.get('answer_correctness'))} |")

    qa = {r["id"]: r for r in a["questions"]}
    qb = {r["id"]: r for r in b["questions"]}
    print("\nPer-question changes:")
    changed = 0
    for qid in sorted(set(qa) & set(qb)):
        for key in FLAGS:
            x, y = qa[qid].get(key), qb[qid].get(key)
            if x is None or y is None or abs(float(x) - float(y)) < 1e-9:
                continue
            changed += 1
            print(f"  {qid:<4} {key:<16} {float(x):.2f} -> {float(y):.2f}  "
                  f"{'IMPROVED' if float(y) > float(x) else 'REGRESSED'}")
    if not changed:
        print("  (none)")

    print("\nRetrieval-score separation (for a refusal threshold):")
    print(f"  before: {separation(a)}")
    print(f"  after:  {separation(b)}")


if __name__ == "__main__":
    main()