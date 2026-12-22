"""Embeddings with a small model that runs on any computer, no GPU or API needed."""

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# BGE models search better when the question (not the passages) has this prefix.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name=MODEL_NAME):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts):
        return np.array(list(self.model.embed(texts)), dtype=np.float32)

    def embed_query(self, text):
        return np.array(list(self.model.embed([QUERY_PREFIX + text]))[0], dtype=np.float32)
