# Company Policy Q&A Assistant (RAG with citations)

A small REST service that answers employee questions using only the company policy documents in `policies/`. Every answer cites the document, section and exact quote it came from. If the documents do not contain the answer, the service says so instead of guessing.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/justynasak/policy-qa-assistant.git
cd policy-qa-assistant
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
```

Open `.env` and put your own Gemini API key in `GEMINI_API_KEY` (free key from https://aistudio.google.com). Never commit `.env`.

## Run the service

```bash
python -m app.main
```

The service listens on port 8000. Set the `PORT` environment variable to change it. The chunks (`chunks.json`) and embeddings (`embeddings.npy`) are included in the repo, so it starts without any preparation. To rebuild them after changing the policies, delete `embeddings.npy` and run `python -m app.ingest`.

## Try it

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much paternity leave do I get?"}'
```

PowerShell:

```powershell
$body = @{ question = "How much paternity leave do I get?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

## Evaluation

With the service running:

```bash
python eval/run_eval.py          # asks the 15 test questions and writes results.csv
python eval/check_contract.py    # checks /health, error cases and that every quote is verbatim
```

`eval/fill_outcomes.py` writes my own judgement of each answer into the `outcome` and `notes` columns of `results.csv`.

## Models used

| Purpose | Model |
|---|---|
| Embeddings | `gemini-embedding-001` (Gemini API) |
| Answer generation | `gemini-3.5-flash-lite` (Gemini API, set with `GEMINI_MODEL`) |

`gemini-3.8-flash` was tried first but timed out repeatedly on the free tier, so the lighter model is used.

## Design choices and reasons

**Document splitting.** Each policy is split at its headings, paragraphs are packed into chunks of up to about 700 characters with a 150-character overlap, and tiny neighbouring sections are merged. This gives 24 chunks from 10 files. Each chunk keeps its file name and section title. Chunks of one or two related rules retrieve precisely, whereas my first settings produced 68 fragments (too small, such as a chunk that only says "Purpose") and then 12 near-whole documents (too coarse).

**Embedding model.** `gemini-embedding-001` through the REST API, with separate task types for documents and questions. A local model (sentence-transformers) was the first choice, but the development machine's Application Control policy blocked PyTorch, so a hosted model was used. Vectors are normalised and compared with cosine similarity in numpy. With only 24 chunks, no vector database is needed, and the vectors are cached in `embeddings.npy`.

**How many chunks are retrieved.** The top 5 chunks are retrieved. They are used to choose up to 4 distinct documents, and the full text of those documents is given to the model. The policies are only 1-2 KB each, so whole documents cost almost nothing. This helps questions that span several documents or sections (for example a hotel limit in the travel policy and the approval rule in the expense policy), and it lets citations point at exact lines.

**Citations.** Every document line is shown to the model with an ID such as `[04_business_travel_policy:12]`. The model returns only the IDs of the lines it relied on. The code then looks up that line in the file to build `doc_id`, the top-level `section` number and the `quote`. As a result, a quote is always word for word from the source file, and the model cannot invent a document, section or quote.

**Refusal.** There are three layers.
1. If the best chunk's similarity score is below 0.60, the service refuses without calling the model.
2. Otherwise the model is told to use only the supplied documents and to return `found: false` when they do not contain the answer.
3. If the model answers but none of its citations are valid, the service refuses instead of returning an uncited answer.

A similarity score alone cannot decide refusals: an unrelated question about pets still scored 0.655 against real policies, while the real matches scored about 0.75. So the model makes the main decision and the score only filters out clearly unrelated questions.

**Errors.** A bad request returns 422 with `{"error": ...}`. If the model provider fails or times out, the service returns 500 with `{"error": ...}`. It never turns a failure into a fake refusal. A 50-second time budget is shared by all calls so each request stays inside the 60-second limit.

**Prompt settings.** Temperature 0 and JSON output, so answers are repeatable and easy to check.

## Results on the 15 test questions

| Result | Count |
|---|---|
| Correct answers | 12 |
| Correct refusals | 3 (questions 13, 14, 15) |
| Failures | 0 |

Full details are in `results.csv`.

On the first run, question 12 (certification repayment and unused leave) was only partially correct: it gave the 50% repayment rate but not the amount owed. Changing the prompt to require the final calculated figure fixed it, and the re-run states NGN 150,000. Question 15 (stock options) was refused by the score filter with a best score of 0.598 against the 0.60 cutoff. That is the right result, but it is close to the line.

## Known limitations

- Answers depend on a hosted model, so speed and availability vary. The free tier has small rate limits, and network drops can produce a 500 error.
- The 0.60 score cutoff was chosen from a handful of examples and is not tuned on a large set. Only 15 test questions were used, so these numbers are a small sample.
- Quotes are whole lines of the policy, which can include more text than the answer strictly needs.
- Only Markdown policies were tested, and retrieval quality on much larger or messier document sets is unknown.
- Models can still make occasional mistakes even at temperature 0.