"""Fill the README benchmark block from three eval reports (real numbers, no hand-typing).

Usage:
    python evals/render_benchmark.py --baseline evals/results/baseline_X.json \
        --phase4 evals/results/hybrid_rerank_Y.json --phase5 evals/results/phase5_Z.json --readme README.md
"""
import argparse
import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

START, END = "<!-- BENCHMARK:START -->", "<!-- BENCHMARK:END -->"
ROWS = [
    ("Context Recall", "context_recall"), ("Faithfulness", "faithfulness"),
    ("Citation Accuracy", "citation_accuracy"), ("Answer Correctness", "answer_correctness"),
    ("Refusal Accuracy", "refusal_accuracy"), ("False Refusal Rate", "false_refusal_rate"),
    ("p50 Latency (ms)", "latency_ms_p50"), ("p95 Latency (ms)", "latency_ms_p95"),
    ("Cost / 1,000 queries ($)", "estimated_cost_per_1000_queries_usd"),
]


def f(v) -> str:
    if v is None:
        return "n/a"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3f}"


def render(reps: list[dict]) -> str:
    heads = ["Baseline: vector, fixed chunks", "Phase 4: + hybrid + rerank", "Phase 5: + layout-aware chunks"]
    out = ["| Metric | " + " | ".join(heads) + " |", "|---|" + "---:|" * 3]
    out.append("| Retrieval mode | " + " | ".join(f"`{r['meta'].get('retrieval_mode', 'vector')}`" for r in reps) + " |")
    out.append("| top_k | " + " | ".join(str(r["meta"].get("top_k", "n/a")) for r in reps) + " |")
    for label, key in ROWS:
        out.append(f"| {label} | " + " | ".join(f(r["metrics"].get(key)) for r in reps) + " |")

    out += ["", "**By category** (Context Recall / Answer Correctness, baseline -> Phase 4 -> Phase 5):", "",
            "| Category | Context Recall | Answer Correctness |", "|---|---|---|"]
    cats = sorted(set().union(*(r["by_category"] for r in reps)))
    for c in cats:
        rec = " -> ".join(f(r["by_category"].get(c, {}).get("context_recall")) for r in reps)
        cor = " -> ".join(f(r["by_category"].get(c, {}).get("answer_correctness")) for r in reps)
        out.append(f"| {c} | {rec} | {cor} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--phase4", required=True)
    ap.add_argument("--phase5", required=True)
    ap.add_argument("--readme", default="README.md")
    a = ap.parse_args()

    paths = [a.baseline, a.phase4, a.phase5]
    reps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    block = render(reps) + "\n\n<sub>Source reports: " + ", ".join(f"`{Path(p).name}`" for p in paths) + "</sub>"
    print(block)

    readme = Path(a.readme)
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"Markers {START} / {END} not found in {readme}")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")
    print(f"\nUpdated {readme}")


if __name__ == "__main__":
    main()