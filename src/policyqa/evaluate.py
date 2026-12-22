"""Score the search: how often is a right page among the top results?"""

import csv


def load_questions(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["gold"] = {int(p) for p in row["gold_pdf_pages"].split("|") if p.strip()}
    return rows


def first_hit_rank(chunks, gold_pages):
    """1-based rank of the first chunk on a gold page, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        if chunk["pdf_page"] in gold_pages:
            return rank
    return None


def score(ranks, cutoffs=(1, 3, 5)):
    """ranks: first-hit rank per question (None = miss). Returns hit rates and MRR."""
    n = len(ranks)
    result = {f"hit@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in cutoffs}
    result["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return result
