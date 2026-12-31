"""Embedding models and a reranker that run on this computer.

WHAT: The same two jobs as `voyage.py`, without sending any text to another company.
WHY:  Real maintenance records are private. Local models also have no price per call and
      no rate limit. Whether they are good enough is measured, not assumed.
HOW:  FastEmbed runs the models with ONNX Runtime, so PyTorch is not needed. Each model
      gets the prefix it was trained with. Texts longer than a model can read are
      counted, because the model ignores the rest.
MATH: similarity = question vector . passage vector (both have length 1)
DOCS: https://qdrant.github.io/fastembed/
"""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from aerolex.search.voyage import Vectors

logger = logging.getLogger(__name__)

MODELS_FOLDER = Path("data/models")
THREADS = 3  # leave one processor core free
BATCH_SIZE = 8  # small, to keep memory use low

# Model: (prefix for a question, prefix for a passage), from each model card.
LOCAL_MODELS: dict[str, tuple[str, str]] = {
    "BAAI/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "nomic-ai/nomic-embed-text-v1.5": ("search_query: ", "search_document: "),
}
LOCAL_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"


class LocalEmbedder:
    """An embedding model on this computer. Downloads the model on first use."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._model = TextEmbedding(model, cache_dir=str(MODELS_FOLDER), threads=THREADS)

    def embed(
        self, texts: Sequence[str], model: str, input_type: Literal["query", "document"]
    ) -> Vectors:
        """Return one vector of length 1 per text, in the same order."""
        if model != self.model:
            raise ValueError(f"{self.model} is loaded, not {model}")
        prefix = LOCAL_MODELS[model][0 if input_type == "query" else 1]
        rows = self._model.embed([prefix + text for text in texts], batch_size=BATCH_SIZE)
        vectors = np.array(list(rows), dtype=np.float32)
        if len(vectors) != len(texts):
            raise ValueError(f"asked for {len(texts)} vectors, got {len(vectors)}")
        result: Vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return result

    def too_long(self, texts: Sequence[str]) -> int:
        """Return how many texts fill the whole space the model can read, so may be cut."""
        tokenizer = self._model.model.tokenizer
        limit = tokenizer.truncation["max_length"]
        prefix = LOCAL_MODELS[self.model][1]
        return sum(len(tokenizer.encode(prefix + text).ids) >= limit for text in texts)


class LocalReranker:
    """A reranker on this computer."""

    def __init__(self, model: str = LOCAL_RERANKER) -> None:
        self._model = TextCrossEncoder(model, cache_dir=str(MODELS_FOLDER), threads=THREADS)

    def rerank(self, question: str, documents: Sequence[str], _model: str = "") -> list[float]:
        """Return one score per document, in the same order."""
        scores = self._model.rerank(question, list(documents), batch_size=BATCH_SIZE)
        return [float(score) for score in scores]
