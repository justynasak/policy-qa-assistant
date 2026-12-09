import json
import os
import time
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_MODEL = "gemini-embedding-001"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
CHUNKS_FILE = Path("chunks.json")
CACHE_FILE = Path("embeddings.npy")
BATCH_SIZE = 50


def _post(url: str, payload: dict, deadline: float | None = None) -> dict:
    """POST with retries, never running past the deadline."""
    headers = {"x-goog-api-key": API_KEY, "Content-Type": "application/json"}
    last_error = None
    for attempt in range(5):
        remaining = (deadline - time.time()) if deadline else 60
        if remaining < 2:
            break
        try:
            r = requests.post(url, headers=headers, json=payload,
                              timeout=min(20, remaining))
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last_error = e
            continue
        if r.status_code in (429, 500, 503):
            time.sleep(min(2 ** attempt, 4))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Embedding service did not respond in time: {last_error}")


def embed_texts(texts: list[str], task_type: str, deadline: float | None = None) -> np.ndarray:
    """Embed texts; returns an (n, dim) array of unit-length vectors."""
    if not API_KEY:
        raise RuntimeError("GEMINI_API_KEY not found. Check your .env file.")
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        payload = {
            "requests": [
                {
                    "model": f"models/{EMBED_MODEL}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task_type,
                }
                for t in batch
            ]
        }
        data = _post(f"{BASE_URL}/models/{EMBED_MODEL}:batchEmbedContents", payload, deadline)
        vectors.extend(e["values"] for e in data["embeddings"])
    m = np.array(vectors, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def load_index():
    """Load chunks and their vectors; embed once and cache to disk."""
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    if CACHE_FILE.exists():
        matrix = np.load(CACHE_FILE)
        if matrix.shape[0] == len(chunks):
            return chunks, matrix
    texts = [f"{c['source']} - {c['section']}\n{c['text']}" for c in chunks]
    matrix = embed_texts(texts, "RETRIEVAL_DOCUMENT")
    np.save(CACHE_FILE, matrix)
    return chunks, matrix


_chunks, _matrix = None, None


def warm_up():
    """Load the index once (called when the server starts)."""
    global _chunks, _matrix
    if _chunks is None:
        _chunks, _matrix = load_index()


def search(question: str, k: int = 4, deadline: float | None = None):
    """Return the top-k chunks with cosine similarity scores."""
    warm_up()
    q = embed_texts([question], "RETRIEVAL_QUERY", deadline)[0]
    scores = _matrix @ q
    top = np.argsort(scores)[::-1][:k]
    return [{**_chunks[i], "score": float(scores[i])} for i in top]


if __name__ == "__main__":
    for q in ["How many days of annual leave do I get?",
              "What is the policy on bringing pets to the office?"]:
        print("\nQ:", q)
        for r in search(q):
            print(f"  {r['score']:.3f}  {r['source']} | {r['section']}")