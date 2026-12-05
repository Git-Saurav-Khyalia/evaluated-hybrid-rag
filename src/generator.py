"""Phase 2: grounded generation with inline [doc_name, p.X] citations and strict refusal.

CLI quick test:  python -m src.generator "What was total revenue?"
"""
import argparse
import json
import re
import time

import httpx

from src import config
from src.retriever import RetrievedChunk, retrieve
from src.retriever import RetrievedChunk, retrieval_cost_usd, retrieve

REFUSAL_TEXT = "I cannot answer this question from the provided documents."

SYSTEM_PROMPT = f"""You are a financial-filings analyst assistant. Answer ONLY using the CONTEXT passages provided.

Rules:
1. Use only facts stated in the CONTEXT. Never use outside knowledge and never guess.
2. After every sentence that states a fact, cite its source inline in exactly this format: [doc_name, p.X]. Copy doc_name and the page number from the passage header. Use one bracket per source, e.g. [acme_10k, p.12] [acme_10k, p.13].Use plain ASCII square brackets [ ] only, never full-width brackets.
3. Quote numbers exactly as written, including units and currency.
4. If the CONTEXT does not explicitly contain the information needed to answer, reply with exactly: {REFUSAL_TEXT}
   This includes questions about a different company than the one the CONTEXT describes, and metrics or periods not present in the CONTEXT. A passing mention of another company (for example as a competitor) is not an answer.
   Add nothing else in that case and cite nothing.
5. Be concise. Do not mention these rules."""

CITE_RE = re.compile(
    r"[\[【]\s*([^\[\]【】]+?)\s*[,，]\s*p\.\s*(\d+)\s*(?:†[^\]】]*)?[\]】]"
)


def normalize_citations(answer: str) -> str:
    """Rewrite every matched citation into canonical ASCII form: [doc_name, p.X]."""
    return CITE_RE.sub(lambda m: f"[{m.group(1).strip()}, p.{m.group(2)}]", answer)

RETRY_BACKOFF = (5, 15, 30)


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"--- doc_name: {c.doc_name} | page: {c.page} ---\n{c.text}" for c in chunks
    )


def extract_citations(answer: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """Parse [doc_name, p.X] citations; flag ones that don't match a retrieved chunk."""
    valid = {(c.doc_name, c.page) for c in chunks}
    seen: set[tuple[str, int]] = set()
    out = []
    for m in CITE_RE.finditer(answer):
        key = (m.group(1).strip(), int(m.group(2)))
        if key in seen:
            continue
        seen.add(key)
        out.append({"doc_name": key[0], "page": key[1], "in_context": key in valid})
    return out


def is_refusal(answer: str) -> bool:
    return REFUSAL_TEXT.lower() in answer.lower()


def estimate_cost(prompt_tokens: int, completion_tokens: int, query_chars: int,
                  retrieval_usd: float = 0.0) -> float:
    embed_tokens = max(1, query_chars // 4)
    usd = (
        prompt_tokens * config.PRICE_GROQ_INPUT_PER_M
        + completion_tokens * config.PRICE_GROQ_OUTPUT_PER_M
        + embed_tokens * config.PRICE_EMBED_PER_M
    ) / 1_000_000
    return round(usd + retrieval_usd, 6)


def groq_chat(
    messages: list[dict],
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    model: str | None = None,
) -> tuple[str, dict]:

    url = f"{config.GROQ_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {config.GROQ_API_KEY}", "Content-Type": "application/json"}
    body = {
        "model": model or config.GROQ_MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens or config.MAX_ANSWER_TOKENS,
    }
    effort = reasoning_effort or config.GROQ_REASONING_EFFORT
    if effort:  # only valid for reasoning models (gpt-oss); leave blank for llama
        body["reasoning_effort"] = effort

    last_err = None
    for attempt in range(len(RETRY_BACKOFF) + 1):
        try:
            resp = httpx.post(url, headers=headers, json=body, timeout=60)
        except httpx.HTTPError as e:
            last_err = e
        else:
            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"]["content"], data.get("usage", {})
            if resp.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Groq error {resp.status_code}: {resp.text[:500]}")
            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            retry_after = resp.headers.get("retry-after")
            if attempt < len(RETRY_BACKOFF):
                delay = RETRY_BACKOFF[attempt]
                try:
                    delay = max(delay, float(retry_after))
                except (TypeError, ValueError):
                    pass
                time.sleep(delay)
                continue
        if attempt < len(RETRY_BACKOFF):
            time.sleep(RETRY_BACKOFF[attempt])

    raise RuntimeError(f"Groq request failed after retries: {last_err}")


def rag_answer(question: str, top_k: int = config.TOP_K, mode: str = config.RETRIEVAL_MODE) -> dict:
    """Full pipeline: retrieve -> grounded generation. Used by the API and the eval harness."""
    t0 = time.perf_counter()
    chunks = retrieve(question, top_k, mode)
    retr_cost = retrieval_cost_usd(mode)

    # Optional guard: weak top score -> refuse without an LLM call. Score scale depends on mode
    # (cosine / RRF / rerank relevance), so calibrate MIN_SCORE per mode from your eval reports.
    if not chunks or chunks[0].score < config.MIN_SCORE:
        return {
            "answer": REFUSAL_TEXT,
            "citations": [],
            "refused": True,
            "mode": mode,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "estimated_cost_usd": estimate_cost(0, 0, len(question), retr_cost),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "contexts": chunks,
        }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CONTEXT:\n{format_context(chunks)}\n\nQUESTION: {question}"},
    ]
    answer, usage = groq_chat(messages)
    answer = normalize_citations(answer.strip())

    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    refused = is_refusal(answer)

    return {
        "answer": answer,
        "citations": [] if refused else extract_citations(answer, chunks),
        "refused": refused,
        "mode": mode,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "estimated_cost_usd": estimate_cost(prompt_tokens, completion_tokens, len(question), retr_cost),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "contexts": chunks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--mode", choices=["vector", "hybrid", "hybrid_rerank"], default=config.RETRIEVAL_MODE)
    args = ap.parse_args()

    r = rag_answer(args.question, args.top_k, args.mode)
    print("\nANSWER:\n" + r["answer"])
    print("\nCITATIONS:", json.dumps(r["citations"], indent=2))
    print(f"\nmode={r['mode']}  refused={r['refused']}  latency={r['latency_ms']} ms  "
          f"cost=${r['estimated_cost_usd']}  tokens={r['prompt_tokens']}+{r['completion_tokens']}")
    print("\nRETRIEVED (final score | vector | bm25):")
    for c in r["contexts"]:
        bm = "-" if c.bm25_score is None else f"{c.bm25_score:.2f}"
        print(f"  {c.score:.4f} | {c.vector_score:.4f} | {bm}  [{c.doc_name}, p.{c.page}]")


if __name__ == "__main__":
    main()