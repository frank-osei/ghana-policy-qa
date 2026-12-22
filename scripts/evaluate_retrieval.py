"""Score keyword, meaning and hybrid search on the test questions.

    uv run python scripts/evaluate_retrieval.py

Writes results/retrieval_scores.md and results/retrieval_details.csv.
Meaning and hybrid search need data/embeddings.npy (run scripts/build_index.py first).
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policyqa.evaluate import first_hit_rank, load_questions, score  # noqa: E402
from policyqa.search import Retriever, load_chunks  # noqa: E402

TOP_K = 5


def main():
    chunks = load_chunks(ROOT / "data" / "chunks.jsonl")
    embeddings_path = ROOT / "data" / "embeddings.npy"
    embedder = embeddings = None
    if embeddings_path.exists():
        from policyqa.embed import Embedder

        embeddings = np.load(embeddings_path)
        embedder = Embedder()
    retriever = Retriever(chunks, embeddings, embedder)
    questions = load_questions(ROOT / "eval" / "questions.csv")

    details = []
    table = []
    for mode in retriever.modes:
        ranks = []
        for q in questions:
            results = retriever.search(q["question"], k=TOP_K, mode=mode)
            rank = first_hit_rank(results, q["gold"])
            ranks.append(rank)
            details.append({
                "mode": mode, "id": q["id"], "question": q["question"],
                "gold_pdf_pages": q["gold_pdf_pages"], "first_hit_rank": rank or "",
                "top_pages": " ".join(str(c["pdf_page"]) for c in results),
            })
        table.append((mode, score(ranks)))

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "retrieval_details.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)

    lines = [
        f"Retrieval scores on {len(questions)} questions (a hit = a right page in the top results).",
        "",
        "| Search | Hit@1 | Hit@3 | Hit@5 | MRR |",
        "|---|---|---|---|---|",
    ]
    for mode, s in table:
        lines.append(
            f"| {mode} | {s['hit@1']:.0%} | {s['hit@3']:.0%} | {s['hit@5']:.0%} | {s['mrr']:.2f} |"
        )
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "retrieval_scores.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
