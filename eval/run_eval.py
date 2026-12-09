import csv
import io
import os
import sys
import time
from pathlib import Path

import requests

BASE_URL = os.getenv("ASK_URL", "http://localhost:8000")
INPUT_CANDIDATES = [Path("eval/test_questions.csv"),
                    Path("eval/Test_questions.csv"),
                    Path("test_questions.csv")]
OUTPUT = Path("results.csv")
FIELDS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]
PAUSE_SECONDS = 2  # small gap between questions to be kind to the free tier


def read_questions():
    path = next((p for p in INPUT_CANDIDATES if p.exists()), None)
    if path is None:
        sys.exit("Could not find test_questions.csv in eval/ or the project root.")
    text = path.read_text(encoding="utf-8-sig")
    delimiter = "\t" if "\t" in text.splitlines()[0] else ","
    rows = []
    for row in csv.DictReader(io.StringIO(text), delimiter=delimiter):
        row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        if row.get("question"):
            rows.append((row.get("id", ""), row["question"]))
    return rows


def ask(question):
    try:
        r = requests.post(f"{BASE_URL}/ask", json={"question": question}, timeout=65)
    except requests.exceptions.RequestException as e:
        return None, f"request failed: {e}"
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}: {r.text[:200]}"
    return r.json(), ""


def load_previous():
    """Keep outcome/notes you already filled in if you re-run the script."""
    if not OUTPUT.exists():
        return {}
    with OUTPUT.open(encoding="utf-8", newline="") as f:
        return {r["id"]: (r.get("outcome", ""), r.get("notes", ""))
                for r in csv.DictReader(f)}


def main():
    questions = read_questions()
    previous = load_previous()
    out_rows = []
    for qid, question in questions:
        print(f"\n[{qid}] {question}")
        data, error = ask(question)
        outcome, notes = previous.get(qid, ("", ""))
        if data is None:
            print("   ERROR:", error)
            out_rows.append({"id": qid, "question": question, "answered": "error",
                             "answer": "", "citations": "", "outcome": outcome,
                             "notes": error})
        else:
            cites = []
            for c in data.get("citations", []):
                ref = f"{c['doc_id']}#{c['section']}"
                if ref not in cites:
                    cites.append(ref)
            print("   answered:", data["answered"])
            print("   answer:  ", data["answer"])
            print("   cites:   ", "; ".join(cites))
            out_rows.append({"id": qid, "question": question,
                             "answered": str(data["answered"]).lower(),
                             "answer": data["answer"], "citations": ";".join(cites),
                             "outcome": outcome, "notes": notes})
        time.sleep(PAUSE_SECONDS)

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)

    answered = sum(1 for r in out_rows if r["answered"] == "true")
    refused = sum(1 for r in out_rows if r["answered"] == "false")
    errors = sum(1 for r in out_rows if r["answered"] == "error")
    print(f"\nSaved {OUTPUT}: {answered} answered, {refused} refused, {errors} errors")


if __name__ == "__main__":
    main()