"""Find the chunks that best match a question.

Three ways to search, so we can compare them:
- keyword: BM25, the classic word-matching score. Good at exact names and numbers.
- meaning: embeddings, which match questions to passages with similar meaning.
- hybrid: both lists merged with reciprocal rank fusion.
"""

import json
import re

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOPWORDS = set(
    "a an and are as at be by for from has have how in is it its of on or that the "
    "this to was what when which who will with does did do much many".split()
)


def tokenize(text):
    tokens = TOKEN_RE.findall(text.lower().replace("¢", ""))
    return [t for t in tokens if t not in STOPWORDS]


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def reciprocal_rank_fusion(rankings, k=60):
    """Merge ranked lists of chunk ids. Items high in any list rise to the top."""
    scores = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda cid: scores[cid], reverse=True)


class Retriever:
    def __init__(self, chunks, embeddings=None, embedder=None):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        self.embeddings = None
        if embeddings is not None:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            self.embeddings = embeddings / np.where(norms == 0, 1, norms)
        self.embedder = embedder

    @property
    def modes(self):
        if self.embeddings is not None and self.embedder is not None:
            return ["keyword", "meaning", "hybrid"]
        return ["keyword"]

    def rank_keyword(self, question, n):
        scores = self.bm25.get_scores(tokenize(question))
        return [int(i) for i in np.argsort(-scores)[:n]]

    def rank_meaning(self, question, n):
        if self.embeddings is None or self.embedder is None:
            raise RuntimeError("No embeddings loaded. Run scripts/build_index.py first.")
        query = self.embedder.embed_query(question)
        query = query / (np.linalg.norm(query) or 1)
        scores = self.embeddings @ query
        return [int(i) for i in np.argsort(-scores)[:n]]

    def search(self, question, k=5, mode="hybrid"):
        """Return the top k chunks for a question."""
        if mode == "hybrid" and "hybrid" not in self.modes:
            mode = "keyword"
        if mode == "keyword":
            ids = self.rank_keyword(question, k)
        elif mode == "meaning":
            ids = self.rank_meaning(question, k)
        elif mode == "hybrid":
            depth = max(50, k)
            ids = reciprocal_rank_fusion(
                [self.rank_keyword(question, depth), self.rank_meaning(question, depth)]
            )[:k]
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return [self.chunks[i] for i in ids]
