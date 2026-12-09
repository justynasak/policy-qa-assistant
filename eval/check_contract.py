import json
import os
import re
from pathlib import Path

import requests

BASE = os.getenv("ASK_URL", "http://localhost:8000")
POLICIES = Path("policies")
all_ok = True


def norm(s):
    """Ignore markdown symbols and extra spaces, like the graders do."""
    s = re.sub(r"[*#\-]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def check(label, condition, detail=""):
    global all_ok
    print("PASS" if condition else "FAIL", "-", label, detail)
    all_ok = all_ok and condition


def post(payload):
    return requests.post(f"{BASE}/ask", json=payload, timeout=65)


r = requests.get(f"{BASE}/health", timeout=10)
check("GET /health returns 200 and status ok",
      r.status_code == 200 and r.json() == {"status": "ok"})

for label, payload in [("missing question", {}),
                       ("empty question", {"question": ""}),
                       ("question over 1000 chars", {"question": "a" * 1001}),
                       ("question is not a string", {"question": 123})]:
    r = post(payload)
    body_ok = r.headers.get("content-type", "").startswith("application/json") and "error" in r.json()
    check(f"{label} -> 422/400 with an error field",
          r.status_code in (400, 422) and body_ok, f"(got {r.status_code})")

TESTS = [
    ("How many days of annual leave do I get after my probation ends?", True),
    ("I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
     "Is that within the limit, and who needs to approve my claim?", True),
    ("Can I bring my dog to the office?", False),
]

for n, (q, should_answer) in enumerate(TESTS):
    print("\nQ:", q)
    r = post({"question": q})
    check("status 200", r.status_code == 200, f"(got {r.status_code})")
    if r.status_code != 200:
        continue
    d = r.json()
    if n == 0:
        print(json.dumps(d, indent=2))
    check("question echoed exactly", d.get("question") == q)
    check("exactly the four contract fields",
          set(d) == {"question", "answered", "answer", "citations"})
    check("answered flag as expected", d.get("answered") is should_answer)
    if d["answered"]:
        check("at least one citation", len(d["citations"]) >= 1)
        for c in d["citations"]:
            path = POLICIES / f"{c['doc_id']}.md"
            check(f"file exists: {c['doc_id']}.md", path.exists())
            if path.exists():
                found = norm(c["quote"]) in norm(path.read_text(encoding="utf-8"))
                check(f"quote is verbatim in {c['doc_id']}", found, "-> " + c["quote"][:70])
            check("section is a number string",
                  isinstance(c["section"], str) and c["section"].isdigit(),
                  f"(section = {c['section']!r})")
    else:
        check("citations empty on a refusal", d["citations"] == [])

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")