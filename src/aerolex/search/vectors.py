"""Turn passages into vectors, so that search can work by meaning.

WHAT: One saved vector per passage and model, and the search over them.
WHY:  "Smoke hood" and "protective breathing equipment" share no word but mean the same.
HOW:  Save every batch at once, under a key made from the model and the exact text. An
      interrupted run continues where it stopped, a changed passage gets a new vector,
      and a missing vector stops the search instead of making it silently worse.
      With about 1,400 passages a plain matrix is exact and fast, so no vector
      database is needed yet.
MATH: similarity = question vector . passage vector (both have length 1)
DOCS: https://docs.voyageai.com/docs/embeddings

Run: python -m aerolex.search.vectors [model]
"""

import base64
import hashlib
import json
import logging
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from aerolex.config import get_settings
from aerolex.search.passages import Passage, SourceKind, load_passages
from aerolex.search.voyage import Vectors, open_voyage

logger = logging.getLogger(__name__)

VECTORS_FOLDER = Path("data/processed/search/vectors")
# Normally 4,500 tokens. Tables have more tokens per character, and one request must stay
# under the 10,000 per minute of an account without a payment method.
BATCH_CHARACTERS = 16_000
BATCH_TEXTS = 128
CONTEXT_CHARACTERS = 400


class MissingVectorError(LookupError):
    """Raised when passages have no vector, so the index is incomplete."""


def vector_text(passage: Passage) -> str:
    """Return the text to embed: the passage, after a line on what it belongs to."""
    name = "AD" if passage.kind is SourceKind.AD else "14 CFR"
    about = passage.about or passage.title
    return (
        f"{name} {passage.source}. {about[:CONTEXT_CHARACTERS]}\n"
        f"{passage.paragraph} {passage.heading}\n{passage.text}"
    )


def _key(model: str, input_type: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{input_type}\n{text}".encode()).hexdigest()


class Embedder(Protocol):
    """Anything that makes vectors: Voyage or a model on this computer."""

    def embed(
        self, texts: Sequence[str], model: str, input_type: Literal["query", "document"]
    ) -> Vectors:
        """Return one vector of length 1 per text, in the same order."""
        ...


class VectorStore:
    """The saved vectors of one model."""

    def __init__(self, model: str, folder: Path = VECTORS_FOLDER) -> None:
        self.model = model
        self.path = folder / f"{model.replace('/', '_')}.jsonl"
        self._saved: dict[str, Vectors] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as file:
                for line in file:
                    if not line.endswith("\n"):
                        raise ValueError(f"{self.path}: the last line is incomplete, delete it")
                    row = json.loads(line)
                    data = base64.b64decode(row["vector"])
                    self._saved[row["key"]] = np.frombuffer(data, dtype=np.float32)

    def missing(self, texts: Sequence[str], input_type: str = "document") -> list[str]:
        """Return the texts without a vector, each once."""
        return [
            text
            for text in dict.fromkeys(texts)
            if _key(self.model, input_type, text) not in self._saved
        ]

    def add(self, texts: Sequence[str], vectors: Vectors, input_type: str = "document") -> None:
        """Save vectors to the file straight away."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            for text, vector in zip(texts, vectors, strict=True):
                key = _key(self.model, input_type, text)
                encoded = base64.b64encode(vector.astype(np.float32).tobytes()).decode()
                file.write(json.dumps({"key": key, "vector": encoded}) + "\n")
                self._saved[key] = vector

    def matrix(self, texts: Sequence[str], input_type: str = "document") -> Vectors:
        """Return one row per text. Stop if any is missing."""
        if missing := self.missing(texts, input_type):
            raise MissingVectorError(f"{self.model}: {len(missing)} of {len(texts)} have no vector")
        rows: Vectors = np.stack([self._saved[_key(self.model, input_type, t)] for t in texts])
        return rows


class MeaningIndex:
    """Scores every passage by how close its meaning is to a question."""

    def __init__(self, passages: Sequence[Passage], store: VectorStore, embedder: Embedder) -> None:
        self._rows = store.matrix([vector_text(passage) for passage in passages])
        self._model = store.model
        self._embedder = embedder

    def scores(self, question: str) -> list[float]:
        """Return one score per passage. The question is not saved."""
        asked = self._embedder.embed([question], self._model, "query")[0]
        return [float(score) for score in self._rows @ asked]


def batches(texts: Sequence[str]) -> Iterator[list[str]]:
    """Group texts so that one request stays under the token limit."""
    batch: list[str] = []
    size = 0
    for text in texts:
        if batch and (size + len(text) > BATCH_CHARACTERS or len(batch) == BATCH_TEXTS):
            yield batch
            batch, size = [], 0
        batch.append(text)
        size += len(text)
    if batch:
        yield batch


def question_vectors(questions: Sequence[str], store: VectorStore, embedder: Embedder) -> Vectors:
    """Return the vectors of questions, asking the model only for new ones."""
    for batch in batches(store.missing(questions, "query")):
        store.add(batch, embedder.embed(batch, store.model, "query"), "query")
    return store.matrix(questions, "query")


def _fill(store: VectorStore, waiting: Sequence[list[str]], embedder: Embedder) -> None:
    for number, batch in enumerate(waiting, start=1):
        store.add(batch, embedder.embed(batch, store.model, "document"))
        logger.info("Batch %d of %d saved", number, len(waiting))


def main() -> None:
    """Make the missing vectors, then prove that every passage has one."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    model = sys.argv[1] if len(sys.argv) > 1 else settings.embedding_model
    texts = [vector_text(passage) for passage in load_passages()]
    store = VectorStore(model)
    waiting = list(batches(store.missing(texts)))
    logger.info("%s: %d passages, %d batches to do", model, len(texts), len(waiting))
    if model.startswith("voyage-"):
        with open_voyage(settings) as voyage:
            _fill(store, waiting, voyage)
            total, limit = voyage.ledger.total(), voyage.ledger.limit_usd
            logger.info("Spent in total: $%.4f of $%.2f", total, limit)
    else:
        from aerolex.search.local import LocalEmbedder  # needs the "local" packages

        local = LocalEmbedder(model)
        logger.info("Texts that are longer than the model reads: %d", local.too_long(texts))
        _fill(store, waiting, local)
    rows = VectorStore(model).matrix(texts)
    logger.info("Complete: %d vectors for %d passages", len(rows), len(texts))


if __name__ == "__main__":
    main()
