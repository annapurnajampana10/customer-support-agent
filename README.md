# Customer Support Agent (RAG + tool calling)

A support assistant for a fictional Indian online store, **Kestrel Goods**. It answers policy questions from a
knowledge base with citations, looks up and acts on orders through verified tools, refuses prompt-injection,
escalates sensitive matters to a human, and says "I don't have that information" instead of guessing.

All data (documents, orders, phone digits) is invented. No real customer data or employer code is used.

## How it works

```
question -> guardrails -> retrieve (BM25, section chunks) -> confidence gate -> LLM <-> tools (max 4 steps) -> citation check -> answer
```

| Part | File | What it does |
|---|---|---|
| Chunking | `supportagent/chunking.py` | whole / fixed-size / by-section strategies, compared in the eval |
| Retrieval | `supportagent/retriever.py` | own BM25, optional dense and hybrid (RRF) retrieval, idf-weighted confidence score |
| Tools | `supportagent/tools.py` | order status, return eligibility, cancel (needs `confirmed=true`), ticket |
| Guardrails | `supportagent/guardrails.py` | injection refusal, fraud/legal escalation, length cap |
| LLM layer | `supportagent/llm.py` | one interface; `ExtractiveLLM` (no LLM baseline), `ScriptedLLM` (tests), `GeminiLLM` |
| Agent | `supportagent/agent.py` | the loop, step cap, citation validation, error handling |
| Web server | `supportagent/server.py` | standard-library HTTP server: `/api/chat`, `/api/source`, one agent per browser session |
| Web UI | `web/` | plain HTML, CSS and JavaScript chat page that shows sources and a step-by-step trace for each answer |

Design choices worth knowing:
- **Order tools need order ID + last 4 phone digits.** A wrong phone and an unknown order return the same error, so nothing leaks.
- **Cancellation is enforced in code**, not just in the prompt: the tool refuses until `confirmed=true`.
- **Low retrieval confidence removes the context**, and the model is told not to answer policy questions from memory.
- **Citations are validated**: ids the model invents are stripped.
- **Everything is testable offline** with a scripted LLM (67 tests).

## Results (measured in this repo)

Retrieval, 30 held-out test questions (`python -m evaluation.retrieval_eval`):

| Chunking | chunks | R@1 | R@3 | MRR |
|---|---|---|---|---|
| whole document | 8 | 0.96 | 1.00 | 0.98 |
| fixed 60 words | 39 | 0.78 | 0.96 | 0.85 |
| **by section** (used) | 43 | 0.91 | 1.00 | 0.95 |

Whole documents score highest only because 8 big chunks make a "hit" easy and would put whole documents in the prompt; sections are the better trade-off.

Answer level, test split (30 questions), same questions and checks for both:

| | answerable (23) | off-topic (6) declined | unanswerable (1) declined |
|---|---|---|---|
| No-LLM extractive baseline | 14 (61%) | 5 | 0 |
| **Gemini (`gemini-3.5-flash-lite`) + retrieval + tools** | **23 (100%)** | **6** | **1** |

Reproduce: `python -m evaluation.run_eval --llm extractive` and `--llm gemini --sleep 5`.
A question counts as correct if the answer contains the expected fact **and** cites the right document.
Only 30 test questions, and one "unanswerable" question, so treat the percentages as indicative, not precise.
The first Gemini run scored 22/23. Both misses were then fixed: one was a retrieval vocabulary gap ("broken" vs "damaged") and one was my checker rejecting an en dash ("5–7" vs "5-7"). The 23/23 above is the re-run after those fixes, so it is a tuned result, not a clean held-out one (see Limitations).
Gemini output varies between runs, so re-running can change a point or two.

## Limitations (honest)

- **Test set was used for debugging.** Gemini's one miss on the test split ("The product arrived broken") was a vocabulary gap: the documents say "damaged", so keyword search missed the section. I added query-side synonyms (broken/cracked/torn -> damaged, shoes -> footwear), which improved the retrieval numbers above. Because that fix came from looking at a test question, the test split is no longer a clean held-out set. A fresh set of questions would be needed for an unbiased number.

- The 62 evaluation questions were written by the same author as the documents, so scores are optimistic. They are good for comparing choices, not for predicting real-world accuracy.
- The confidence gate is lexical. It declined 71% of off-topic/unanswerable test questions; shop-like questions it cannot answer ("Is the iPhone in stock?") get through, so the prompt must handle them.
- Guardrails are regex heuristics, not a security boundary. Real protection is structural (verification, confirmation).
- The Gemini client was verified by hand in a live chat (policy question with citation, order lookup, confirm-then-cancel, off-topic refusal). The optional embedding retriever (`--dense`) has not been run.
- Model names change: `gemini-2.5-flash` returned a 404 for new accounts, so the default is `gemini-3.5-flash-lite` and can be set with `GEMINI_MODEL` in `.env`.
- Orders are a JSON file; tickets are a JSONL file. No database, no auth. A cancellation lives in memory only and is lost on restart.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                  # 67 tests, no key needed
python -m supportagent.cli "How long do I have to return shoes?"          # extractive baseline
cp .env.example .env     # put your free Gemini key in it
python -m supportagent.cli --mode gemini --debug      # chat; try: cancel order KG100205, phone 1189
streamlit run app.py
```

### Web interface

```bash
python -m supportagent.server                 # offline baseline, http://127.0.0.1:8000
python -m supportagent.server --mode gemini   # real LLM; order lookups and cancellation work here
```

![Chat UI in offline mode](docs/ui-offline.png)

Each answer carries its sources (click one to read the exact text) and a short trace: message check, retrieval match strength, tool calls, and token use. Order demo buttons are disabled in offline mode because the baseline has no tools. The screenshot is the offline baseline, not Gemini.

The server uses only the Python standard library and binds to `127.0.0.1`. It is a demo server: no login, no rate limiting, sessions kept in memory. Browser behaviour (tool flow, confirm-then-cancel, error and retry, phone width, dark mode) was checked with Playwright against a scripted stand-in LLM; that script is not part of the repo.

Test orders: `KG100204` / `9054` (shipped), `KG100205` / `1189` (cancellable), `KG100203` / `3306` (mixed returns).

## Ideas for next steps
Hybrid retrieval with a real embedding model (`--dense`), LLM-as-judge for faithfulness, tracing, a real database, a larger human-written question set.

MIT License.
