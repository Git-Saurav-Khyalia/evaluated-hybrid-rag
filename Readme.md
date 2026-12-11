# Evaluated Hybrid-RAG over SEC Filings

![eval-gate](https://github.com/<user>/<repo>/actions/workflows/eval-gate.yml/badge.svg)

A retrieval-augmented QA system over NVIDIA's FY2025 Form 10-K, built to be **measured, not assumed**:
every retrieval and chunking change was benchmarked against a 40-question golden dataset, and a CI gate
blocks merges that degrade faithfulness or retrieval recall.

- **Hybrid retrieval**: BM25 + vector search fused with Reciprocal Rank Fusion, reranked by Cohere `rerank-v3.5`.
- **Grounded answers**: inline `[doc_name, p.X]` citations that are verified against the retrieved chunks, and strict refusal when the context lacks the answer.
- **Layout-aware ingestion**: financial tables stay intact as markdown with their Item/Note heading.
- **Automated evaluation**: Context Recall, Faithfulness (LLM-as-a-judge), Citation Accuracy, Refusal Accuracy, p95 latency, cost per 1,000 queries.
- **Runs in a tiny footprint**: no PyTorch, no local models, no vector DB. Peak RSS was **48 MB** with the full index loaded (measured with `src.inspect_db`; check the live API with `GET /health`).

## Architecture

```mermaid
flowchart LR
  subgraph ING["Offline ingestion"]
    PDF["10-K and earnings PDFs"] --> LAY["Layout-aware parser: PyMuPDF words to rows, markdown tables"]
    LAY --> CH["Section-aware chunks with page numbers"]
    CH --> EMB["Gemini embeddings"]
    EMB --> DB[("SQLite: text + float32 blobs")]
  end
  subgraph QRY["Online query path"]
    Q["Question"] --> NQ["Query normalization"]
    NQ --> VEC["Vector search: NumPy cosine"]
    NQ --> BM["BM25: rank-bm25"]
    DB --> VEC
    DB --> BM
    VEC --> RRF["Reciprocal Rank Fusion"]
    BM --> RRF
    RRF --> RR["Cohere rerank-v3.5"]
    RR --> GEN["Groq generation: grounded prompt"]
    GEN --> OUT["Answer with citations, or strict refusal"]
  end
  subgraph EV["Automated evaluation"]
    GOLD["Golden dataset: 40 questions"] --> HAR["Eval harness"]
    OUT -.-> HAR
    HAR --> REP["JSON report: recall, faithfulness, citations, refusal, latency, cost"]
    REP --> GATE["GitHub Actions gate: faithfulness >= 0.85, recall >= 0.80"]
  end
```

**Stack:** PyMuPDF · SQLite + NumPy · rank-bm25 · Gemini embeddings · Cohere rerank-v3.5 · Groq (`openai/gpt-oss-120b`) · FastAPI + Uvicorn + Pydantic.

## Benchmark

40 questions over the NVIDIA FY2025 10-K: 14 exact-number lookups, 11 table questions, 10 multi-hop (computed from two or more figures), and 5 unanswerable refusal tests.

<!-- BENCHMARK:START -->
| Metric | Baseline: vector, fixed chunks | Phase 4: + hybrid + rerank | Phase 5: + layout-aware chunks |
|---|---:|---:|---:|
| Retrieval mode | `vector` | `hybrid_rerank` | `hybrid_rerank` |
| top_k | 5 | 5 | 8 |
| Context Recall | 0.886 | 0.914 | 0.857 |
| Faithfulness | 1.000 | 1.000 | 1.000 |
| Citation Accuracy | 0.933 | 0.833 | 0.931 |
| Answer Correctness | 0.857 | 0.857 | 0.829 |
| Refusal Accuracy | 0.800 | 0.800 | 0.800 |
| False Refusal Rate | 0.143 | 0.143 | 0.171 |
| p50 Latency (ms) | 10,513 | 9,207 | 9,905 |
| p95 Latency (ms) | 13,424 | 10,760 | 15,154 |
| Cost / 1,000 queries ($) | 0.347 | 2.342 | 2.369 |

**By category** (Context Recall / Answer Correctness, baseline -> Phase 4 -> Phase 5):

| Category | Context Recall | Answer Correctness |
|---|---|---|
| exact_number | 0.786 -> 0.929 -> 0.857 | 0.929 -> 0.929 -> 0.857 |
| multi_hop | 1.000 -> 0.900 -> 0.700 | 0.900 -> 0.800 -> 0.700 |
| table | 0.909 -> 0.909 -> 1.000 | 0.727 -> 0.818 -> 0.909 |
| unanswerable | n/a -> n/a -> n/a | n/a -> n/a -> n/a |

<sub>Source reports: `baseline_20261128_032912.json`, `hybrid_rerank_20261203_004514.json`, `phase5_20261205_231655.json`</sub>
<!-- BENCHMARK:END -->

| Metric | Definition |
|---|---|
| Context Recall | Fraction of a question's gold evidence phrases found in the retrieved chunks |
| Faithfulness | LLM judge: share of the answer's atomic claims supported by the retrieved context |
| Citation Accuracy | Answer cites at least one chunk, every citation matches a retrieved chunk, and one cited page holds gold evidence |
| Refusal Accuracy | Share of unanswerable questions correctly refused (False Refusal Rate is the mirror on answerable ones) |
| Cost / 1,000 queries | Groq tokens + query embedding + rerank, from real usage counts and configurable prices |

## Documented Failure Modes and Architectural Fixes

### 1. Full-width bracket citations were silently dropped
**Symptom:** after switching generation to `openai/gpt-oss-120b`, answers were correct (FY2025 revenue of $130,497M) but `citations` came back empty.
**Root cause:** the model emitted `【doc, p.38】`, while the parser only matched ASCII `[...]`.
**Impact:** Citation Accuracy would have scored a correct answer as uncited, a parser bug masquerading as a model failure.
**Fix:** a tolerant citation regex (both bracket styles, optional `†...` suffix), `normalize_citations()` to canonical `[doc, p.X]` form before parsing and returning, a prompt rule, and regression tests in `tests/test_generator.py`.
**Lesson:** pin parsing behavior with tests, and re-run the eval after every model swap.

### 2. Financial tables were retrieved but misread
**Symptom:** in the baseline, table questions had Context Recall 0.909 but Answer Correctness only 0.727: the right page was found, the wrong cell was used.
**Root cause:** plain PDF text extraction emits one table cell per line, so the row/column association (FY2025 vs FY2024) is lost.
**Fix (Phase 5):** rebuild rows from word coordinates, render tables as markdown, keep each table as one atomic chunk prefixed with its Item/Note heading and caption (oversized tables split by rows with the header repeated), and pack prose by sentence. Retrieval upgrades alone moved table correctness only from 0.727 to 0.818; layout-aware chunking flipped T07 and T10 from 0.00 to 1.00.
**Tooling:** `python -m src.ingest --preview FILE --page N` shows exactly what the chunker produced.

### 3. Cross-encoder reranking trades multi-hop coverage for precision
**Symptom:** hybrid + rerank lifted exact-number recall from 0.786 to 0.929, but multi-hop recall fell from 1.000 to 0.900 and multi-hop correctness from 0.900 to 0.800 (M04, M06, M07, M09, M10 regressed). Cost rose from $0.347 to $2.342 per 1,000 queries.
**Likely cause:** the reranker scores each chunk independently against the question, so it favors the single most topical chunk over complementary ones, and the second hop gets evicted from the top 5.
**Mitigations:** tables are atomic (both fiscal-year columns in one chunk), `top_k` raised from 5 to 8, rerank pool from 20 to 30.
**Status: partially mitigated.** M05, M06 and M08 still show the trade-off. Next candidates are query decomposition or a diversity step. Retrieval mode is a config switch (`RETRIEVAL_MODE=vector|hybrid|hybrid_rerank`), so the 6.7x cost of rerank can be weighed against measured gains.

### 4. Retrieval scores cannot separate unanswerable questions
**Symptom:** for "What was AMD's total revenue?" (U01), the top retrieval score was 0.825 in Phase 4 and 0.856 in Phase 5, above the weakest answerable question (0.793 in Phase 4). The other four unanswerable questions scored 0.218-0.663 and were separable.
**Root cause:** the 10-K mentions AMD as a competitor, so the query is on-topic without the filing containing the figure. Relevance is not answerability.
**Fix:** layered refusal instead of a threshold: (1) a prompt scope rule (other companies, missing metrics or periods get the refusal sentence; a passing mention is not an answer); (2) an exact refusal sentence with a detector; (3) the LLM judge flags unsupported claims in Faithfulness; (4) `MIN_SCORE` exists as an optional cost pre-filter, off by default, never the safety mechanism.

## CI Regression Gate

`.github/workflows/eval-gate.yml` runs on PRs and pushes to `main`:

1. `pytest`: parsing, fusion and dataset-integrity tests, no API calls.
2. Ingest `data/sample/*_sample.pdf`, a small excerpt built from the filing by `scripts/make_ci_fixture.py`. It holds the pages the smoke questions need, plus distractor pages (competitor and executive mentions) and filler. The full PDF is never committed.
3. `run_eval.py --validate --smoke`: every smoke evidence phrase exists in the fixture corpus.
4. `run_eval.py --smoke`: 10 questions (3 exact, 2 table, 3 multi-hop, 2 unanswerable). **The build fails (exit 1) if Faithfulness < 0.85 or Context Recall < 0.80**, and also if either metric is missing (fail closed). Exit 2 means an incomplete run (rate limits).
5. The JSON report is uploaded as an artifact and a metrics table goes to the job summary.

The smoke gate guards pipeline integrity on a small corpus. Absolute quality numbers come from the full benchmark above.

## Quickstart

```powershell
git clone https://github.com/<user>/<repo>.git; cd <repo>
python -m venv .venv; .venv\Scripts\Activate.ps1      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                 # add GEMINI_API_KEY, GROQ_API_KEY, COHERE_API_KEY
# put the 10-K PDF(s) in data\raw\
python -m src.ingest                                   # chunk, embed, store in data/rag.db
python -m src.inspect_db --query "What was total revenue?"   # sanity check + memory report
python -m uvicorn src.app:app --port 8000
```

```powershell
$body = @{ question = "What was NVIDIA's operating income for fiscal year 2025?"; mode = "hybrid_rerank" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8000/health         # chunk count and live RSS in MB
```
Swagger UI: `http://127.0.0.1:8000/docs`. The response includes the answer, citations, `latency_ms`, `estimated_cost_usd`, and the retrieved pages.

## Reproduce the evaluation

```powershell
python evals/run_eval.py --validate                              # free: gold evidence exists in your corpus
python evals/run_eval.py --mode vector --label baseline          # full run (resume with --resume)
python evals/run_eval.py --mode hybrid_rerank --delay 7          # 7s delay respects Cohere trial limits
python evals/compare.py evals\results\<before>.json evals\results\<after>.json
python evals/render_benchmark.py --baseline <b>.json --phase4 <p4>.json --phase5 <p5>.json --readme README.md
```

## Repository layout

```
src/        ingest.py, retriever.py, generator.py, query.py, embeddings.py, db.py, app.py, config.py
evals/      golden_dataset.json, run_eval.py, compare.py, render_benchmark.py, results/
tests/      unit tests (no API calls)
scripts/    make_ci_fixture.py
data/       raw/ (gitignored PDFs), sample/ (CI fixture), rag.db (gitignored)
```

## Limitations

- One filing and 40 questions: enough to catch regressions and show trade-offs, not to claim general accuracy.
- The judge and the generator are the same model (`openai/gpt-oss-120b`), which tends to make faithfulness scores lenient.
- Gold answers were written from the filing and checked against the corpus with `--validate`; they should be spot-checked against the PDF.
- Tables that continue across a page break become two chunks; heading detection targets 10-K `Item N.` / `Note N` patterns; scanned PDFs would need OCR.
- Reranking costs roughly 6.7x more per query than vector-only in this setup; whether that pays off depends on the traffic's mix of exact and multi-hop questions.
- The CI fixture excerpt is taken from a public SEC filing (source: SEC EDGAR).