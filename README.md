# Ask Ghana's 2027 Budget

Ask a question about Ghana's **2027 Budget Statement and Economic Policy** and get a short answer with the page it came from.

Work in progress (Week 4 of 12). Live app and retrieval scores coming soon.

## How it works

1. **Read:** the 317-page PDF is read page by page. Table rows are rebuilt from word positions so they stay on one line.
2. **Chunk:** each page is cut at the budget's numbered paragraphs into chunks of up to 1,200 characters. A chunk never crosses a page, so every chunk has one page to cite.
3. **Search:** three ways, so they can be compared: keyword (BM25), meaning (embeddings from `BAAI/bge-small-en-v1.5`) and hybrid (both, merged with reciprocal rank fusion).
4. **Answer:** the top 5 chunks go to Gemini 3.5 Flash Lite, which must answer only from them and cite each fact, or say the budget doesn't say.

## Run it

```powershell
uv sync
uv run python scripts/build_index.py "path\to\2027-Budget-Statement-and-Economic-Policy.pdf"
uv run python scripts/evaluate_retrieval.py
uv run streamlit run app.py
```

The budget PDF is on the [Ministry of Finance site](https://mofep.gov.gh/publications/budget-statements). The answers need a free Gemini API key in a `GEMINI_API_KEY` environment variable. Without one, the app still shows the matching passages.
