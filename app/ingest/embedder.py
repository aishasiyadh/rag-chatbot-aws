"""Turn text into embedding vectors with an open-source model.

fastembed runs the model with ONNX Runtime on the CPU: no GPU, no API calls,
no cost, and the text never leaves the machine. The model (about 130 MB) is
downloaded once on first use and cached.

bge models are trained to embed questions and passages slightly differently
(questions get an instruction prefix), so there are two methods. Documents and
questions must use the same model, or their vectors cannot be compared.
"""

from __future__ import annotations

import os
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[np.ndarray]: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    def __init__(self, model_name: str, dim: int, cache_dir: str | None = None):
        from fastembed import TextEmbedding  # imported here so tests need no model

        self.dim = dim
        self._model = TextEmbedding(model_name, cache_dir=cache_dir or os.environ.get("FASTEMBED_CACHE_PATH"))

    def embed_passages(self, texts: Sequence[str]) -> list[np.ndarray]:
        vectors = list(self._model.passage_embed(list(texts)))
        self._check(vectors)
        return vectors

    def embed_query(self, text: str) -> np.ndarray:
        vector = next(iter(self._model.query_embed(text)))
        self._check([vector])
        return vector

    def _check(self, vectors: list[np.ndarray]) -> None:
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(f"model returned {len(vectors[0])}-d vectors, expected {self.dim}")
