"""Gemini embeddings over REST (no SDK, minimal RAM) with rate-limit handling."""
import sys
import time

import httpx
import numpy as np

from src import config

API_BASE = "https://generativelanguage.googleapis.com/v1beta"

RATE_LIMIT_BACKOFF = (15, 30, 60)       # seconds on HTTP 429; last value repeats
SERVER_BACKOFF = (2, 4, 8, 16, 32)      # seconds on 5xx / network errors; last value repeats

_last_call_at = 0.0  # monotonic timestamp of the previous API call


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _throttle() -> None:
    """Enforce a minimum gap between consecutive embedding API calls."""
    wait = config.EMBED_DELAY_SECONDS - (time.monotonic() - _last_call_at)
    if wait > 0:
        time.sleep(wait)


def _pick_delay(schedule: tuple, attempt: int, resp: httpx.Response | None = None) -> float:
    delay = float(schedule[min(attempt, len(schedule) - 1)])
    if resp is not None:  # honor the server's Retry-After if it asks for longer
        try:
            delay = max(delay, float(resp.headers.get("Retry-After", "")))
        except ValueError:
            pass
    return delay


def _log(msg: str) -> None:
    print(f"\n  [embed] {msg}", file=sys.stderr, flush=True)


def embed_texts(
    texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT", throttle: bool = True
) -> np.ndarray:
    """Embed a batch of texts. Returns an (n, dim) float32 array of L2-normalized vectors.

    L2-normalizing here means cosine similarity == dot product at query time.
    """
    global _last_call_at

    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in.")

    model = config.EMBED_MODEL
    url = f"{API_BASE}/models/{model}:batchEmbedContents"
    body = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": t}]},
                "taskType": task_type,
                "outputDimensionality": config.EMBED_DIM,
            }
            for t in texts
        ]
    }
    headers = {"x-goog-api-key": config.GEMINI_API_KEY, "Content-Type": "application/json"}

    last_err = None
    for attempt in range(config.EMBED_MAX_RETRIES + 1):
        if throttle:
            _throttle()
        try:
            resp = httpx.post(url, headers=headers, json=body, timeout=60)
        except httpx.HTTPError as e:
            _last_call_at = time.monotonic()
            last_err = e
            delay = _pick_delay(SERVER_BACKOFF, attempt)
            _log(f"network error ({e.__class__.__name__}); retry in {delay:.0f}s")
            time.sleep(delay)
            continue
        _last_call_at = time.monotonic()

        if resp.status_code == 429:
            last_err = RuntimeError(f"HTTP 429: {resp.text[:200]}")
            delay = _pick_delay(RATE_LIMIT_BACKOFF, attempt, resp)
            _log(f"429 rate limit (attempt {attempt + 1}); sleeping {delay:.0f}s")
            time.sleep(delay)
            continue
        if resp.status_code in (500, 502, 503, 504):
            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            delay = _pick_delay(SERVER_BACKOFF, attempt, resp)
            _log(f"server error {resp.status_code}; retry in {delay:.0f}s")
            time.sleep(delay)
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini embed error {resp.status_code}: {resp.text[:500]}")

        vecs = [e["values"] for e in resp.json()["embeddings"]]
        return _normalize(np.asarray(vecs, dtype=np.float32))

    raise RuntimeError(f"Gemini embedding failed after {config.EMBED_MAX_RETRIES} retries: {last_err}")


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text], task_type="RETRIEVAL_QUERY", throttle=False)[0]