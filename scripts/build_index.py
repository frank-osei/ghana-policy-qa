"""Build the search index from the budget PDF.

    uv run python scripts/build_index.py path/to/2027-Budget-Statement.pdf

Writes data/chunks.jsonl (the text) and data/embeddings.npy (the meaning search).
Add --no-embed to only write the chunks.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policyqa.chunking import chunk_document  # noqa: E402
from policyqa.pdf_text import read_pdf  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf")
    parser.add_argument("--no-embed", action="store_true")
    args = parser.parse_args()

    chunks = chunk_document(read_pdf(args.pdf))
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    with open(data / "chunks.jsonl", "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks to data/chunks.jsonl")

    if args.no_embed:
        return
    from policyqa.embed import MODEL_NAME, Embedder

    print(f"Embedding with {MODEL_NAME}. The first run downloads the model (about 70 MB).")
    start = time.time()
    vectors = Embedder().embed_passages([c["text"] for c in chunks])
    np.save(data / "embeddings.npy", vectors)
    print(f"Wrote embeddings {vectors.shape} to data/embeddings.npy in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
