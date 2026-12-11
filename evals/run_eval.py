"""Phase 3-6: automated RAG evaluation harness with CI regression gate.

Usage (from the repo root):
    python evals/run_eval.py --validate                 # free: check golden evidence exists in your corpus
    python evals/run_eval.py --validate --smoke         # same, smoke questions only (used by CI)
    python evals/run_eval.py --smoke                    # 10-question subset; enforces the CI gate
    python evals/run_eval.py --smoke --no-gate          # same, but report only (never fails)
    python evals/run_eval.py --label baseline           # full 40-question run
    python evals/run_eval.py --label baseline --resume  # continue after rate-limit failures
    python evals/run_eval.py --mode hybrid_rerank --retrieval-only   # retrieval metrics only, no Groq calls

Exit codes: 0 = ok / gate passed, 1 = gate failed, 2 = incomplete run (errors, usually rate limits).
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # lets `python evals/run_eval.py` import src.* on Windows/Linux

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.db import connect, get_meta  # noqa: E402
from src.generator import CITE_RE, format_context, groq_chat, rag_answer  # noqa: E402
from src.retriever import retrieval_cost_usd, retrieve  # noqa: E402

# Windows consoles default to cp1252; model output may contain other characters.
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "golden_dataset.json"
RESULTS_DIR = EVAL_DIR / "results"

# ----------------------------------------------------------------------------- matching

def norm(s: str) -> str:
    """Lowercase, drop '$', glue '%' to its number, collapse whitespace (PDF tables split cells)."""
    s = s.lower().replace("$", " ")
    s = re.sub(r"\s+%", "%", s)
    return re.sub(r"\s+", " ", s).strip()


def phrase_in(text_norm: str, item: str) -> bool:
    """Token-boundary-aware match; 'a|b' means either alternative. '2.94' won't match '12.94'."""
    for alt in item.split("|"):
        a = norm(alt)
        if a and re.search(r"(?<![\w.,])" + re.escape(a) + r"(?!\w|,\d)", text_norm):
            return True
    return False


def context_recall(evidence: list[str], contexts) -> tuple[float, list[bool]]:
    text = " ".join(norm(c.text) for c in contexts)
    found = [phrase_in(text, e) for e in evidence]
    return (sum(found) / len(found) if found else 1.0), found


def citation_check(citations: list[dict], contexts, evidence: list[str]) -> tuple[bool, bool]:
    """Returns (citation_ok, citation_valid)."""
    if not citations:
        return False, False
    valid = all(c["in_context"] for c in citations)
    cited = {(c["doc_name"], c["page"]) for c in citations if c["in_context"]}
    text = " ".join(norm(c.text) for c in contexts if (c.doc_name, c.page) in cited)
    supports = any(phrase_in(text, e) for e in evidence)
    return (valid and supports), valid


# ----------------------------------------------------------------------------- LLM judge

JUDGE_SYSTEM = """You are a strict, impartial evaluator of a retrieval-augmented QA system.
You are given CONTEXT passages, a QUESTION, a REFERENCE ANSWER and the SYSTEM ANSWER.

Tasks:
1. Split the SYSTEM ANSWER into atomic factual claims (ignore citation markers and filler).
2. Count how many claims are supported by the CONTEXT. A claim is supported only if the CONTEXT
   states it explicitly or it follows by simple arithmetic from numbers in the CONTEXT.
   Anything relying on outside knowledge is unsupported.
3. Decide whether the SYSTEM ANSWER is correct, i.e. it conveys the same key facts as the
   REFERENCE ANSWER (rounding differences up to about 0.1 percentage point are fine).
   If the REFERENCE ANSWER is REFUSE, answer_correct must be false.

Return ONLY one JSON object, no markdown fences:
{"claims_total": <int>, "claims_supported": <int>, "answer_correct": <true|false>, "reason": "<one short sentence>"}"""


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in judge output: {text[:200]!r}")
    return json.loads(m.group(0))


def judge_answer(q: dict, answer: str, contexts) -> dict:
    """API failures raise RuntimeError (question is retried on --resume); parse failures are recorded."""
    reference = q["expected_answer"] if q["category"] != "unanswerable" else "REFUSE"
    user = (
        f"CONTEXT:\n{format_context(contexts)}\n\n"
        f"QUESTION: {q['question']}\n\n"
        f"REFERENCE ANSWER: {reference}\n\n"
        f"SYSTEM ANSWER: {CITE_RE.sub('', answer)}"
    )
    text, usage = groq_chat(
        [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
        max_tokens=config.JUDGE_MAX_TOKENS,
        model=config.JUDGE_MODEL,
    )
    cost = (
        int(usage.get("prompt_tokens", 0)) * config.PRICE_GROQ_INPUT_PER_M
        + int(usage.get("completion_tokens", 0)) * config.PRICE_GROQ_OUTPUT_PER_M
    ) / 1_000_000
    out = {"cost": cost, "error": None}
    try:
        j = parse_json(text)
        total = max(0, int(j["claims_total"]))
        supported = max(0, min(int(j["claims_supported"]), total))
        out.update(
            claims_total=total,
            claims_supported=supported,
            faithfulness=(supported / total) if total else None,
            answer_correct=bool(j["answer_correct"]),
            reason=str(j.get("reason", ""))[:300],
        )
    except (ValueError, KeyError, TypeError) as e:
        out["error"] = f"{e.__class__.__name__}: {e}"
    return out


# ----------------------------------------------------------------------------- per-question

def evaluate_question(q: dict, top_k: int, judge: bool, mode: str, retrieval_only: bool = False) -> dict:
    answerable = q["category"] != "unanswerable"

    if retrieval_only:  # measure retrieval only: no generation, no judge, no Groq quota
        t0 = time.perf_counter()
        contexts = retrieve(q["question"], top_k, mode)
        r = {
            "answer": None, "refused": None, "citations": [], "contexts": contexts,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "estimated_cost_usd": retrieval_cost_usd(mode),
            "prompt_tokens": 0, "completion_tokens": 0,
        }
    else:
        r = rag_answer(q["question"], top_k, mode)
        contexts = r["contexts"]

    rec = {
        "id": q["id"], "category": q["category"], "question": q["question"],
        "expected_answer": q["expected_answer"], "answerable": answerable,
        "answer": r["answer"], "refused": r["refused"], "citations": r["citations"],
        "latency_ms": r["latency_ms"], "estimated_cost_usd": r["estimated_cost_usd"],
        "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
        "retrieved": [{"doc_name": c.doc_name, "page": c.page, "score": round(c.score, 4)} for c in contexts],
        "context_recall": None, "evidence_found": None,
        "citation_ok": None, "citation_valid": None, "refusal_correct": None,
        "faithfulness": None, "claims_total": None, "claims_supported": None,
        "answer_correct": None, "judge_reason": None, "judge_error": None, "judge_cost_usd": 0.0,
    }

    if answerable:
        rec["context_recall"], rec["evidence_found"] = context_recall(q["evidence"], contexts)
        if not retrieval_only:
            if r["refused"]:
                rec["answer_correct"] = False
            else:
                rec["citation_ok"], rec["citation_valid"] = citation_check(
                    r["citations"], contexts, q["evidence"]
                )
    elif not retrieval_only:
        rec["refusal_correct"] = bool(r["refused"])

    if judge and not retrieval_only and not r["refused"]:
        j = judge_answer(q, r["answer"], contexts)
        rec["judge_cost_usd"] = round(j["cost"], 6)
        rec["judge_error"] = j["error"]
        if not j["error"]:
            rec["faithfulness"] = j["faithfulness"]
            rec["claims_total"] = j["claims_total"]
            rec["claims_supported"] = j["claims_supported"]
            rec["judge_reason"] = j["reason"]
            if answerable:
                rec["answer_correct"] = j["answer_correct"]
    return rec


# ----------------------------------------------------------------------------- aggregation

def mean(values) -> float | None:
    xs = [v for v in values if v is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def b(x):
    return None if x is None else float(x)


def aggregate(records: list[dict]) -> tuple[dict, dict]:
    ans = [r for r in records if r["answerable"]]
    unans = [r for r in records if not r["answerable"]]
    generated = [r for r in ans if r["refused"] is not None]
    answered = [r for r in generated if not r["refused"]]
    lat = [r["latency_ms"] for r in records]
    cost = [r["estimated_cost_usd"] for r in records]

    metrics = {
        "n_questions": len(records),
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "context_recall": mean(r["context_recall"] for r in ans),
        "faithfulness": mean(r["faithfulness"] for r in records),
        "citation_accuracy": mean(b(r["citation_ok"]) for r in answered),
        "citation_validity": mean(b(r["citation_valid"]) for r in answered),
        "refusal_accuracy": mean(b(r["refusal_correct"]) for r in unans),
        "false_refusal_rate": round(sum(r["refused"] for r in generated) / len(generated), 4) if generated else None,
        "answer_correctness": mean(b(r["answer_correct"]) for r in ans),
        "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1) if lat else None,
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
        "estimated_cost_per_1000_queries_usd": round(sum(cost) / len(cost) * 1000, 4) if cost else None,
        "judge_cost_total_usd": round(sum(r["judge_cost_usd"] for r in records), 4),
        "judge_parse_errors": sum(1 for r in records if r["judge_error"]),
    }

    by_cat = {}
    for cat in sorted({r["category"] for r in records}):
        rs = [r for r in records if r["category"] == cat]
        by_cat[cat] = {
            "n": len(rs),
            "context_recall": mean(r["context_recall"] for r in rs),
            "answer_correctness": mean(b(r["answer_correct"]) for r in rs),
            "faithfulness": mean(r["faithfulness"] for r in rs),
            "citation_accuracy": mean(b(r["citation_ok"]) for r in rs),
            "refusal_accuracy": mean(b(r["refusal_correct"]) for r in rs),
            "latency_ms_p95": round(float(np.percentile([r["latency_ms"] for r in rs], 95)), 1),
        }
    return metrics, by_cat


def fmt(x) -> str:
    return "n/a" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def print_summary(label: str, metrics: dict, by_cat: dict) -> None:
    print(f"\n==================== EVAL SUMMARY: {label} ====================")
    rows = [
        ("Context Recall", "context_recall"), ("Faithfulness", "faithfulness"),
        ("Citation Accuracy", "citation_accuracy"), ("  (citation validity)", "citation_validity"),
        ("Refusal Accuracy", "refusal_accuracy"), ("  (false refusal rate)", "false_refusal_rate"),
        ("Answer Correctness", "answer_correctness"),
        ("p50 Latency (ms)", "latency_ms_p50"), ("p95 Latency (ms)", "latency_ms_p95"),
        ("Cost / 1,000 queries ($)", "estimated_cost_per_1000_queries_usd"),
    ]
    for name, key in rows:
        print(f"  {name:<28}{fmt(metrics[key])}")
    print(f"  {'Questions':<28}{metrics['n_questions']} "
          f"({metrics['n_answerable']} answerable / {metrics['n_unanswerable']} unanswerable)")
    print(f"  {'Judge cost, total ($)':<28}{fmt(metrics['judge_cost_total_usd'])}"
          f"   judge parse errors: {metrics['judge_parse_errors']}")
    print("\n  By category:")
    print(f"  {'category':<14}{'n':>3}  {'recall':>7} {'correct':>8} {'faith':>7} {'cite':>7} {'refuse':>7}")
    for cat, m in by_cat.items():
        print(f"  {cat:<14}{m['n']:>3}  {fmt(m['context_recall']):>7} {fmt(m['answer_correctness']):>8} "
              f"{fmt(m['faithfulness']):>7} {fmt(m['citation_accuracy']):>7} {fmt(m['refusal_accuracy']):>7}")


# ----------------------------------------------------------------------------- CI gate

def check_gate(metrics: dict, retrieval_only: bool = False) -> list[str]:
    """Regression gate. Fails closed: a missing metric counts as a failure."""
    checks = [("context_recall", config.GATE_MIN_CONTEXT_RECALL)]
    if not retrieval_only:
        checks.append(("faithfulness", config.GATE_MIN_FAITHFULNESS))
    problems = []
    for key, floor in checks:
        v = metrics.get(key)
        if v is None:
            problems.append(f"{key} unavailable (no scores were produced)")
        elif v < floor:
            problems.append(f"{key} {v:.3f} is below the required {floor:.2f}")
    return problems


def write_github_summary(tag: str, metrics: dict, gate_on: bool, failures: list[str]) -> None:
    """Append a metrics table to the GitHub Actions job summary (no-op outside Actions)."""
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    verdict = "FAILED" if failures else ("passed" if gate_on else "report only")
    lines = [f"## Eval gate `{tag}`: {verdict}", "", "| Metric | Value |", "|---|---:|"]
    for name, key in (("Context Recall", "context_recall"), ("Faithfulness", "faithfulness"),
                      ("Citation Accuracy", "citation_accuracy"), ("Refusal Accuracy", "refusal_accuracy"),
                      ("Answer Correctness", "answer_correctness"), ("p95 latency (ms)", "latency_ms_p95"),
                      ("Cost / 1,000 queries ($)", "estimated_cost_per_1000_queries_usd")):
        lines.append(f"| {name} | {fmt(metrics.get(key))} |")
    lines += [""] + [f"- **{f}**" for f in failures]
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- dataset / validate

def load_dataset(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["questions"]


def validate(questions: list[dict], full: bool = True) -> int:
    problems = []
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        problems.append("duplicate question ids")
    cats: dict[str, int] = {}
    for q in questions:
        cats[q["category"]] = cats.get(q["category"], 0) + 1
    print(f"Dataset: {len(questions)} questions {cats}, smoke subset: "
          f"{sum(1 for q in questions if q.get('smoke'))}")
    if full and (len(questions) != 40 or cats.get("unanswerable") != 5):
        problems.append("expected 40 questions including exactly 5 unanswerable")

    conn = connect(config.DB_PATH)
    chunks = [norm(r[0]) for r in conn.execute("SELECT text FROM chunks")]
    conn.close()
    if not chunks:
        raise SystemExit("No chunks in the DB. Run: python -m src.ingest")

    for q in questions:
        if q["category"] == "unanswerable":
            continue
        for e in q["evidence"]:
            if not any(phrase_in(t, e) for t in chunks):
                problems.append(f"{q['id']}: evidence {e!r} not found in any chunk")

    print("\nMulti-hop co-location (can ONE chunk answer it?):")
    for q in questions:
        if q["category"] == "multi_hop":
            together = any(all(phrase_in(t, e) for e in q["evidence"]) for t in chunks)
            print(f"  {q['id']}: {'yes' if together else 'NO '}")

    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        print("\nFor each missing phrase, check the PDF: either the golden value is wrong, or the PDF text "
              "extraction split the number (that would be a real ingestion failure mode worth documenting).")
        return 1
    print("OK: every evidence phrase appears in the ingested corpus.")
    return 0


# ----------------------------------------------------------------------------- main

def load_checkpoint(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate the RAG pipeline on the golden dataset.")
    ap.add_argument("--dataset", type=Path, default=DATASET_PATH)
    ap.add_argument("--label", default=None, help="report name (defaults to the retrieval mode)")
    ap.add_argument("--mode", choices=["vector", "hybrid", "hybrid_rerank"], default=config.RETRIEVAL_MODE)
    ap.add_argument("--retrieval-only", action="store_true",
                    help="evaluate retrieval only (Context Recall); no generation or judge calls")
    ap.add_argument("--smoke", action="store_true", help="run only questions flagged smoke=true (enforces the gate)")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N selected questions")
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge (saves API quota)")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds to sleep between questions")
    ap.add_argument("--resume", action="store_true", help="continue from the checkpoint of this label")
    ap.add_argument("--validate", action="store_true", help="check dataset evidence against the DB and exit")
    ap.add_argument("--ids", default=None, help="comma-separated question ids to run, e.g. M04,M06")
    ap.add_argument("--no-gate", action="store_true", help="with --smoke: report only, never fail")
    args = ap.parse_args()
    args.label = args.label or args.mode
    if args.retrieval_only:
        args.no_judge = True

    questions = load_dataset(args.dataset)
    if args.validate:
        qs = [q for q in questions if q.get("smoke")] if args.smoke else questions
        return validate(qs, full=not args.smoke)

    selected = [q for q in questions if q.get("smoke")] if args.smoke else questions
    if args.limit:
        selected = selected[: args.limit]
    if args.ids:
        wanted = {s.strip().upper() for s in args.ids.split(",")}
        selected = [q for q in selected if q["id"] in wanted]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = (f"{args.label}{'_smoke' if args.smoke else ''}"
           f"{'_retrieval' if args.retrieval_only else ''}{'_subset' if args.ids else ''}")
    ckpt = RESULTS_DIR / f"_checkpoint_{tag}.jsonl"
    if ckpt.exists() and not args.resume:
        ckpt.unlink()
    done = load_checkpoint(ckpt)

    print(f"Running {len(selected)} questions | generator={config.GROQ_MODEL} mode={args.mode} "
          f"judge={'off' if args.no_judge else config.JUDGE_MODEL} top_k={args.top_k}"
          + (f" | resuming, {len(done)} already done" if done else ""))

    records, errors = [], []
    for i, q in enumerate(selected, 1):
        if q["id"] in done:
            records.append(done[q["id"]])
            continue
        try:
            rec = evaluate_question(q, args.top_k, judge=not args.no_judge,
                                    mode=args.mode, retrieval_only=args.retrieval_only)
        except Exception as e:  # rate limits etc.: not checkpointed, so --resume retries it
            errors.append((q["id"], str(e)[:200]))
            print(f"[{i}/{len(selected)}] {q['id']} ERROR: {str(e)[:150]}")
            continue
        with open(ckpt, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        records.append(rec)

        status = f"refused={rec['refused']}"
        if rec["answerable"]:
            status += f" recall={fmt(rec['context_recall'])} cite={rec['citation_ok']} correct={rec['answer_correct']}"
        else:
            status += f" refusal_correct={rec['refusal_correct']}"
        if rec["faithfulness"] is not None:
            status += f" faith={rec['faithfulness']:.2f}"
        print(f"[{i}/{len(selected)}] {q['id']} {status} {rec['latency_ms']:.0f}ms")
        time.sleep(args.delay)

    if not records:
        print("No successful questions; nothing to report.")
        return 2

    metrics, by_cat = aggregate(records)
    gate_on = args.smoke and not args.no_gate
    gate_failures = check_gate(metrics, args.retrieval_only) if gate_on else []

    conn = connect(config.DB_PATH)
    meta = {
        "label": args.label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "smoke": args.smoke,
        "incomplete": bool(errors),
        "retrieval_mode": args.mode,
        "retrieval_only": args.retrieval_only,
        "rrf_k": config.RRF_K if args.mode != "vector" else None,
        "hybrid_candidates": config.HYBRID_CANDIDATES if args.mode != "vector" else None,
        "rerank_model": config.COHERE_RERANK_MODEL if args.mode == "hybrid_rerank" else None,
        "rerank_candidates": config.RERANK_CANDIDATES if args.mode == "hybrid_rerank" else None,
        "generator_model": config.GROQ_MODEL,
        "judge_model": None if args.no_judge else config.JUDGE_MODEL,
        "embed_model": get_meta(conn, "embed_model"),
        "chunk_config": get_meta(conn, "chunk_config"),
        "top_k": args.top_k,
        "min_score": config.MIN_SCORE,
        "dataset": str(args.dataset.name),
    }
    conn.close()

    report = {
        "meta": meta,
        "metrics": metrics,
        "by_category": by_cat,
        "gate": {
            "enabled": gate_on,
            "min_faithfulness": config.GATE_MIN_FAITHFULNESS,
            "min_context_recall": config.GATE_MIN_CONTEXT_RECALL,
            "failures": gate_failures,
        },
        "errors": [{"id": i, "error": e} for i, e in errors],
        "questions": records,
    }
    out = RESULTS_DIR / f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print_summary(tag, metrics, by_cat)
    print(f"\nReport saved: {out}")
    write_github_summary(tag, metrics, gate_on, gate_failures)

    if errors:
        print(f"\n{len(errors)} question(s) failed (usually rate limits): {[e[0] for e in errors]}")
        print("Re-run the same command with --resume")
        return 2

    if gate_on:
        if gate_failures:
            for f_ in gate_failures:
                print(f"::error::Eval gate FAILED: {f_}")
            print("\nGATE: FAILED")
            return 1
        print(f"\nGATE: passed (faithfulness >= {config.GATE_MIN_FAITHFULNESS}, "
              f"context recall >= {config.GATE_MIN_CONTEXT_RECALL})")
    return 0


if __name__ == "__main__":
    sys.exit(main())