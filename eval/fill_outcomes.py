import csv
from pathlib import Path

PATH = Path("results.csv")

JUDGEMENTS = {
    "1": ("correct", ""),
    "2": ("correct", ""),
    "3": ("correct", ""),
    "4": ("correct", ""),
    "5": ("correct", ""),
    "6": ("correct", ""),
    "7": ("correct", ""),
    "8": ("correct", ""),
    "9": ("correct", ""),
    "10": ("correct", ""),
    "11": ("correct", ""),
        "12": ("correct",
           "First run was partially_correct: the answer gave the 50% repayment but not the "
           "amount owed. Fixed by changing the prompt to require the final calculated figure; "
           "the re-run now states NGN 150,000 and the leave payout, with both documents cited."),
    "13": ("correct_refusal", ""),
    "14": ("correct_refusal", ""),
    "15": ("correct_refusal",
           "Correct refusal, but it was made by the similarity pre-filter (best score 0.598 "
           "against a cutoff of 0.60) before the model saw the question. It is close to the "
           "cutoff, so a similar question could be blocked by mistake."),
}

with PATH.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)

for row in rows:
    outcome, notes = JUDGEMENTS.get(row["id"].strip(), ("", ""))
    row["outcome"] = outcome
    row["notes"] = notes

with PATH.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

counts = {}
for r in rows:
    counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
print(len(rows), "rows updated:", counts)