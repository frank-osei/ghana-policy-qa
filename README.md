# Ask Ghana's 2027 Budget

Ask a question about Ghana's **2027 Budget Statement and Economic Policy** and get a short answer with the page it came from.

**Try it:** https://ghana-budget-2027.streamlit.app

Example: *"What will the national daily minimum wage be in 2027?"* gives GH¢25.04, up from GH¢21.77, effective 1 January 2027, cited to page 61 (PDF page 70), para. 660-664.

## Retrieval scores

The answer can only be right if the search finds the right page first. I wrote 28 questions, each with the page that answers it, and checked every page against the PDF. A hit means a right page is in the top results.

| Search | Right page first | In top 3 | In top 5 | MRR |
|---|---|---|---|---|
| Keyword (BM25) | **75%** | 86% | 89% | **0.81** |
| Meaning (embeddings) | 43% | 64% | 68% | 0.53 |
| Hybrid (both) | 61% | **93%** | **93%** | 0.73 |

The app sends the top 5 passages to the model, so "in top 5" decides whether the model sees the answer. The app uses hybrid search.

Full results per question: [results/retrieval_details.csv](results/retrieval_details.csv).

## What I found

- **Meaning search was the weakest on its own.** Budget questions are full of exact names and figures ("Big Push", "Eurobond", "GH¢"). Keyword search matches those exactly. A small embedding model blurs them.
- **Combining both was best.** Hybrid found the right page in the top 5 for 26 of 28 questions.
- **It says when it doesn't know.** Asked about Bitcoin, which the budget doesn't cover, it replies "The 2027 Budget Statement doesn't say." It doesn't make something up.
- **Tables are harder.** Of the 3 table questions, the Accra Metropolitan Assembly ceiling is the one keyword search missed.

## How it works

1. **Read:** the 317-page PDF is read page by page. Table rows are rebuilt from word positions so each row stays on one line.
2. **Chunk:** each page is cut at the budget's numbered paragraphs into 823 chunks of up to 1,200 characters. A chunk never crosses a page, so every chunk has one page to cite. Contents pages are left out.
3. **Search:** keyword (BM25), meaning (`BAAI/bge-small-en-v1.5` embeddings, which run on any computer) and hybrid (both lists merged with reciprocal rank fusion).
4. **Answer:** Gemini 3.5 Flash Lite gets the top 5 chunks and must answer only from them, cite each fact, or say the budget doesn't say.

Citations give the printed page, the PDF page and the paragraph numbers, so anyone can check them against the [official PDF](https://mofep.gov.gh/publications/budget-statements).

## What's inside

| Path | What it is |
|---|---|
| `app.py` | The web app (Streamlit) |
| `src/policyqa/` | PDF reading, chunking, search, answering and scoring |
| `scripts/build_index.py` | Builds `data/chunks.jsonl` and `data/embeddings.npy` from the PDF |
| `scripts/evaluate_retrieval.py` | Scores the three search methods |
| `eval/questions.csv` | The 28 test questions with their checked pages |
| `tests/` | 23 tests, run on every push |

## Run it yourself

```powershell
uv sync
uv run python scripts/build_index.py "path\to\2027-Budget-Statement-and-Economic-Policy.pdf"
uv run python scripts/evaluate_retrieval.py
uv run streamlit run app.py
```

Answers need a free Gemini API key in a `GEMINI_API_KEY` environment variable. Without one, the app still shows the matching passages.

## Limits

- 28 questions is a small test. Treat the scores as a guide, not a final measure.
- The scores measure the search, not the written answers. I checked answers by hand on a few questions.
- One document only. The budget's appendix tables are long, and numbers deep in them are the hardest to find.
- Free tier: each visitor can ask 15 questions, and Google allows 500 answers a day on the free key.

Week 4 of my 12-week AI build challenge. MIT licence.
