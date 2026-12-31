"""Tests for the local models. No model is downloaded: a stand-in replaces it."""

from collections.abc import Iterator

import numpy as np
import pytest

pytest.importorskip("fastembed")

from aerolex.search import local

NOMIC = "nomic-ai/nomic-embed-text-v1.5"


class FakeModel:
    """Remembers what it was asked for."""

    seen: tuple[str, ...] = ()

    def __init__(self, *_: object, **__: object) -> None: ...

    def embed(self, texts: list[str], **_: object) -> Iterator[np.ndarray]:
        FakeModel.seen = tuple(texts)
        return (np.array([3.0, 4.0]) for _ in texts)

    def rerank(self, _question: str, documents: list[str], **_: object) -> Iterator[float]:
        return (float(len(document)) for document in documents)


@pytest.fixture(autouse=True)
def no_download(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local, "TextEmbedding", FakeModel)
    monkeypatch.setattr(local, "TextCrossEncoder", FakeModel)


def test_question_and_passage_get_their_own_prefix() -> None:
    embedder = local.LocalEmbedder(NOMIC)
    embedder.embed(["bolt"], NOMIC, "query")
    assert FakeModel.seen == ("search_query: bolt",)
    embedder.embed(["bolt"], NOMIC, "document")
    assert FakeModel.seen == ("search_document: bolt",)


def test_vectors_have_length_one() -> None:
    rows = local.LocalEmbedder(NOMIC).embed(["a", "b"], NOMIC, "document")
    assert rows.shape == (2, 2)
    assert np.allclose(rows, [0.6, 0.8])


def test_wrong_model_name_is_refused() -> None:
    with pytest.raises(ValueError, match="is loaded"):
        local.LocalEmbedder(NOMIC).embed(["a"], "another-model", "query")


def test_rerank_keeps_the_order_of_the_documents() -> None:
    assert local.LocalReranker().rerank("q", ["aaa", "a"]) == [3.0, 1.0]
