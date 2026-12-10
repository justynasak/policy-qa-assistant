import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

import requests
from dotenv import load_dotenv

from app.retrieve import search

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

POLICY_DIR = Path("policies")
TOP_K = 5            # chunks retrieved
MAX_DOCS = 4         # documents given to the model
MIN_SCORE = 0.60     # loose pre-filter; the model makes the real decision
TOTAL_BUDGET = 50    # seconds for the whole request (contract limit is 60)
REFUSAL_TEXT = "The policy documents do not contain information about this."

SYSTEM_PROMPT = """You are a company policy assistant. Answer the employee's question using ONLY the policy documents provided. Every line of a document starts with an ID like [04_business_travel_policy:12].

Rules:
1. Use only facts stated in the documents. Never use outside knowledge, never guess, never fill gaps.
2. If the documents do not contain the answer, set "found" to false. A document on a nearby topic is not an answer.
3. If the question has several parts, answer every part the documents cover. If only part is covered, answer that part and say plainly which part the documents do not cover.
4. When the question needs a calculation or comparison (for example an amount against a limit), do it using numbers from the documents, and always state the final calculated figure, not just the percentage or formula.
5. Be concise and use plain language. Keep exact numbers, currency, limits and conditions.
6. In "citations" list the line IDs (exactly as written, like "04_business_travel_policy:12") of the lines that support the facts in your answer. Cite only lines you actually rely on, cite every document you used, and choose lines with real content (not headings or the header/disclaimer lines).

Respond with JSON only: {"found": true or false, "answer": "...", "citations": ["doc_id:line", ...]}"""


@lru_cache(maxsize=None)
def load_doc(doc_id: str):
    """Read a policy file into rows: line number, text, top-level section number."""
    path = POLICY_DIR / f"{doc_id}.md"
    rows, section = [], ""
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        m = re.match(r"^#{1,6}\s*(\d+)\.", line.strip())
        if m:
            section = m.group(1)
        rows.append({"n": n, "text": line.rstrip(), "section": section})
    return rows


def render_doc(doc_id: str) -> str:
    lines = [f"[{doc_id}:{r['n']}] {r['text'].strip()}"
             for r in load_doc(doc_id) if r["text"].strip()]
    return f"=== DOCUMENT {doc_id} ===\n" + "\n".join(lines)


CITE_RE = re.compile(r"^\s*\[?([\w\-]+):(\d+)\]?\s*$")


def resolve_citations(ids, allowed_docs):
    """Turn line IDs into {doc_id, section, quote}, using the real file text."""
    out, seen = [], set()
    for cid in ids:
        m = CITE_RE.match(str(cid))
        if not m:
            continue
        doc_id, n = m.group(1), int(m.group(2))
        if doc_id not in allowed_docs or (doc_id, n) in seen:
            continue
        row = next((r for r in load_doc(doc_id) if r["n"] == n), None)
        if not row or not row["section"] or row["text"].lstrip().startswith("#"):
            continue
        quote = re.sub(r"^\s*[-*+]\s+", "", row["text"]).strip()
        if not quote:
            continue
        seen.add((doc_id, n))
        out.append({"doc_id": doc_id, "section": row["section"], "quote": quote})
    return out


def _generate(prompt: str, deadline: float) -> str:
    headers = {"x-goog-api-key": API_KEY, "Content-Type": "application/json"}
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 1500,
            "responseMimeType": "application/json",
        },
    }
    last_error = None
    for attempt in range(4):
        remaining = deadline - time.time()
        if remaining < 3:
            break
        try:
            r = requests.post(URL, headers=headers, json=body, timeout=min(25, remaining))
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last_error = e
            continue
        if r.status_code in (429, 500, 503):
            time.sleep(max(0, min(3 * (attempt + 1), deadline - time.time() - 5)))
            continue
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))
    raise RuntimeError(f"The model provider did not respond in time: {last_error}")


def ask(question: str):
    """Return (contract_response, debug_info)."""
    deadline = time.time() + TOTAL_BUDGET
    refusal = {"question": question, "answered": False,
               "answer": REFUSAL_TEXT, "citations": []}

    hits = search(question, k=TOP_K, deadline=deadline)
    best = hits[0]["score"] if hits else 0.0
    debug = {"best_score": round(best, 3)}

    # Layer 1: nothing even remotely relevant was retrieved
    if best < MIN_SCORE:
        debug["reason"] = "low_score"
        return refusal, debug

    docs = []
    for h in hits:
        d = Path(h["source"]).stem
        if d not in docs:
            docs.append(d)
    docs = docs[:MAX_DOCS]
    debug["docs"] = docs

    prompt = ("Policy documents:\n\n" + "\n\n".join(render_doc(d) for d in docs)
              + f"\n\nQuestion: {question}")
    raw = _generate(prompt, deadline)
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip()).strip()
    data = json.loads(raw)  # a bad reply raises, which becomes a 500 error

    # Layer 2: the model decides whether the documents really answer it
    if not data.get("found") or not str(data.get("answer", "")).strip():
        debug["reason"] = "model_refused"
        return refusal, debug

    citations = resolve_citations(data.get("citations", []), set(docs))
    if not citations:
        debug["reason"] = "answer_had_no_valid_citation"
        return refusal, debug

    debug["reason"] = "answered"
    return {"question": question, "answered": True,
            "answer": str(data["answer"]).strip(), "citations": citations}, debug


if __name__ == "__main__":
    for q in ["How many days of annual leave do I get after my probation ends?",
              "Can I bring my dog to the office?"]:
        result, debug = ask(q)
        print("\nQ:", q)
        print(json.dumps(result, indent=2))
        print("debug:", debug)