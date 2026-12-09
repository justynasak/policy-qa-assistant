import json
import os
import time

import requests
from dotenv import load_dotenv

from app.retrieve import search

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

TOP_K = 4
MIN_SCORE = 0.60  # very loose pre-filter; the LLM makes the real decision
REFUSAL_TEXT = "I could not find this in the company policy documents."

SYSTEM_PROMPT = """You are a company policy assistant. Answer the employee's question using ONLY the policy excerpts provided.

Rules:
1. Use only facts stated in the excerpts. Never use outside knowledge or guess.
2. If the excerpts do not contain the answer, set "found" to false and leave "answer" empty. A topic that is only loosely related does not count as an answer.
3. If the answer is in the excerpts, be concise and include exact numbers, limits and conditions.
4. List in "sources" only the file names of excerpts you actually used.

Respond with JSON only: {"found": true or false, "answer": "...", "sources": ["file.md"]}"""


def _generate(prompt: str) -> str:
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
        try:
            r = requests.post(URL, headers=headers, json=body, timeout=30)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last_error = e
            print(f"  (attempt {attempt + 1} timed out, retrying...)")
            continue
        if r.status_code in (429, 500, 503):
            print(f"  (status {r.status_code}, waiting before retry...)")
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))
    raise RuntimeError(f"Gemini did not respond after 4 attempts: {last_error}")


def ask(question: str) -> dict:
    hits = search(question, k=TOP_K)
    best = hits[0]["score"] if hits else 0.0

    # Layer 1: nothing even remotely relevant was retrieved
    if best < MIN_SCORE:
        return {"found": False, "answer": REFUSAL_TEXT, "sources": [], "best_score": best}

    excerpts = "\n\n".join(
        f"[Source: {h['source']} | Section: {h['section']}]\n{h['text']}" for h in hits
    )
    prompt = f"Policy excerpts:\n\n{excerpts}\n\nQuestion: {question}"
    raw = _generate(prompt)

    # Layer 2: the LLM decides whether the excerpts really answer it
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"found": False, "answer": REFUSAL_TEXT, "sources": [], "best_score": best}

    if not data.get("found") or not data.get("answer"):
        return {"found": False, "answer": REFUSAL_TEXT, "sources": [], "best_score": best}

    valid = {h["source"] for h in hits}
    sources = [s for s in data.get("sources", []) if s in valid] or [hits[0]["source"]]
    return {"found": True, "answer": data["answer"], "sources": sources, "best_score": best}


if __name__ == "__main__":
    for q in ["How many days of annual leave do I get?",
              "What is the policy on bringing pets to the office?"]:
        print("\nQ:", q)
        print(json.dumps(ask(q), indent=2))
