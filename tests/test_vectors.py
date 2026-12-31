"""Tests for the spending guard, the Voyage client and the vector store. Nothing is paid."""

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pytest

from aerolex.search import voyage as voyage_module
from aerolex.search.passages import Passage, SourceKind
from aerolex.search.vectors import (
    BATCH_CHARACTERS,
    BATCH_TEXTS,
    MeaningIndex,
    MissingVectorError,
    VectorStore,
    batches,
    question_vectors,
    vector_text,
)
from aerolex.search.voyage import MAX_ATTEMPTS, Voyage, VoyageError
from aerolex.spending import Ledger, SpendingLimitError, UnknownPriceError

MODEL = "voyage-4-lite"


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(1.0, tmp_path / "spending.jsonl")


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Do not really wait, but note how long it would have been."""
    waited: list[float] = []
    monkeypatch.setattr(voyage_module.time, "sleep", waited.append)
    return waited


def embedding_reply(request: httpx.Request) -> httpx.Response:
    """Answer like Voyage, but in the wrong order: [length, 1] for every text."""
    texts = json.loads(request.content)["input"]
    data = [{"index": i, "embedding": [len(t), 1.0]} for i, t in enumerate(texts)]
    return httpx.Response(200, json={"data": data[::-1], "usage": {"total_tokens": 10}})


def client(ledger: Ledger, reply: Callable[[httpx.Request], httpx.Response]) -> Voyage:
    return Voyage("secret", ledger, httpx.MockTransport(reply))


# --- Spending ---


def test_cost_is_added_up(ledger: Ledger) -> None:
    assert ledger.total() == 0
    assert ledger.add("claude-sonnet-5-6", 1_000_000, 10_000) == pytest.approx(2.10)
    ledger.add("voyage-4-large", 500_000)
    assert ledger.total() == pytest.approx(2.16)


def test_calls_stop_at_the_limit(ledger: Ledger) -> None:
    ledger.check(MODEL)
    ledger.add("claude-sonnet-5-6", 500_000)  # exactly the limit of $1
    with pytest.raises(SpendingLimitError):
        ledger.check(MODEL)
    with pytest.raises(SpendingLimitError), client(ledger, embedding_reply) as voyage:
        voyage.embed(["a"], MODEL, "query")


def test_model_without_a_price_is_refused(ledger: Ledger) -> None:
    with pytest.raises(UnknownPriceError):
        ledger.check("new-model")


# --- Voyage ---


def test_vectors_keep_the_order_and_have_length_one(ledger: Ledger) -> None:
    with client(ledger, embedding_reply) as voyage:
        rows = voyage.embed(["aa", "bbbb"], MODEL, "document")
    assert np.allclose(np.linalg.norm(rows, axis=1), 1)
    assert np.allclose(rows[:, 0] / rows[:, 1], [2, 4])
    assert ledger.total() > 0


def test_request_is_complete_and_never_cut(ledger: Ledger) -> None:
    seen: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return embedding_reply(request)

    with client(ledger, reply) as voyage:
        voyage.embed(["a"], MODEL, "query")
    assert seen[0].headers["authorization"] == "Bearer secret"
    assert json.loads(seen[0].content) == {
        "input": ["a"],
        "model": MODEL,
        "input_type": "query",
        "truncation": False,
    }


def test_rate_limit_waits_and_then_succeeds(ledger: Ledger, waits: list[float]) -> None:
    replies = iter([httpx.Response(429), httpx.Response(503)])
    with client(ledger, lambda r: next(replies, None) or embedding_reply(r)) as voyage:
        assert len(voyage.embed(["a"], MODEL, "query")) == 1
    assert waits == [65.0, 4.0]


def test_calls_are_spaced_before_the_limit_is_reached(ledger: Ledger, waits: list[float]) -> None:
    transport = httpx.MockTransport(embedding_reply)  # every answer reports 10 tokens
    slow = Voyage("s", ledger, transport, tokens_per_minute=20, calls_per_minute=100)
    slow.embed(["a"], MODEL, "query")
    assert waits == []
    slow.embed(["b"], MODEL, "query")
    assert waits == [pytest.approx(30, abs=1)]  # 10 of 20 tokens: half a minute

    few = Voyage("s", ledger, transport, tokens_per_minute=10**6, calls_per_minute=3)
    few.embed(["a"], MODEL, "query")
    few.embed(["b"], MODEL, "query")
    assert waits[1:] == [pytest.approx(20, abs=1)]


def test_endless_rate_limit_fails_loudly(ledger: Ledger, waits: list[float]) -> None:
    with (
        pytest.raises(VoyageError, match="gave up"),
        client(ledger, lambda _: httpx.Response(429)) as voyage,
    ):
        voyage.embed(["a"], MODEL, "query")
    assert len(waits) == MAX_ATTEMPTS - 1
    assert ledger.total() == 0


def test_wrong_request_is_not_repeated(ledger: Ledger, waits: list[float]) -> None:
    with (
        pytest.raises(VoyageError, match="400"),
        client(ledger, lambda _: httpx.Response(400, text="too long")) as voyage,
    ):
        voyage.embed(["a"], MODEL, "query")
    assert waits == []


def test_missing_answers_are_an_error(ledger: Ledger) -> None:
    def reply(_: httpx.Request) -> httpx.Response:
        data = [{"index": 0, "embedding": [1.0], "relevance_score": 0.5}]
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 1}})

    with client(ledger, reply) as voyage:
        with pytest.raises(VoyageError, match="got 1"):
            voyage.embed(["a", "b"], MODEL, "query")
        with pytest.raises(VoyageError, match="got 1"):
            voyage.rerank("q", ["a", "b"], "rerank-3")


def test_rerank_scores_return_to_the_order_of_the_documents(ledger: Ledger) -> None:
    def reply(_: httpx.Request) -> httpx.Response:
        data = [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 1}})

    with client(ledger, reply) as voyage:
        assert voyage.rerank("q", ["a", "b"], "rerank-3") == [0.2, 0.9]


# --- The store ---


def test_interrupted_run_continues(tmp_path: Path) -> None:
    store = VectorStore(MODEL, tmp_path)
    store.add(["a"], np.array([[1, 0]], dtype=np.float32))
    again = VectorStore(MODEL, tmp_path)
    assert again.missing(["a", "b", "b"]) == ["b"]
    with pytest.raises(MissingVectorError, match="1 of 2"):
        again.matrix(["a", "b"])
    again.add(["b"], np.array([[0, 1]], dtype=np.float32))
    assert VectorStore(MODEL, tmp_path).matrix(["b", "a"]).tolist() == [[0, 1], [1, 0]]


def test_question_and_passage_vectors_are_kept_apart(tmp_path: Path) -> None:
    store = VectorStore(MODEL, tmp_path)
    store.add(["a"], np.array([[1, 0]], dtype=np.float32), "query")
    assert store.missing(["a"]) == ["a"]
    assert store.missing(["a"], "query") == []


def test_question_is_paid_only_once(tmp_path: Path, ledger: Ledger) -> None:
    store = VectorStore(MODEL, tmp_path)
    with client(ledger, embedding_reply) as voyage:
        question_vectors(["a", "bb"], store, voyage)
        spent = ledger.total()
        assert question_vectors(["bb", "a"], store, voyage).shape == (2, 2)
    assert ledger.total() == spent


def test_batches_lose_nothing_and_respect_the_limits() -> None:
    texts = ["x" * 9_000] * 5 + ["y" * 30_000] + ["z"] * 300
    groups = list(batches(texts))
    assert [text for group in groups for text in group] == texts
    assert all(len(g) == 1 or sum(map(len, g)) <= BATCH_CHARACTERS for g in groups)
    assert all(len(g) <= BATCH_TEXTS for g in groups)


def test_vector_text_names_the_source_and_keeps_the_whole_passage() -> None:
    passage = Passage(
        passage_id="1",
        kind=SourceKind.AD,
        source="2024-03-04",
        title="Code 27",
        paragraph="(g)",
        heading="Inspection",
        text="Within 30 days, inspect." * 100,
        about="Loose bolts. " + "x" * 1000,
        url="",
        as_of="2024-01-01",
    )
    text = vector_text(passage)
    assert text.startswith("AD 2024-03-04. Loose bolts.")
    assert text.endswith(passage.text)
    assert len(text) < len(passage.text) + 500


def test_meaning_index_scores_every_passage_and_needs_all_vectors(
    tmp_path: Path, ledger: Ledger
) -> None:
    passages = [
        Passage(
            passage_id=text,
            kind=SourceKind.RULE,
            source="91.7",
            title="",
            paragraph="",
            heading="",
            text=text,
            about="",
            url="",
            as_of="2026-12-28",
        )
        for text in ("one", "two")
    ]
    store = VectorStore(MODEL, tmp_path)
    with client(ledger, embedding_reply) as voyage:
        with pytest.raises(MissingVectorError):
            MeaningIndex(passages, store, voyage)
        store.add([vector_text(p) for p in passages], np.eye(2, dtype=np.float32))
        scores = MeaningIndex(passages, store, voyage).scores("abc")
    assert scores == pytest.approx([3 / 10**0.5, 1 / 10**0.5])
    assert store.missing(["abc"], "query") == ["abc"]  # what users ask is not kept


def test_one_attempt_does_not_wait(ledger: Ledger, waits: list[float]) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(429, text="slow down"))
    with (
        Voyage("key", ledger, transport, attempts=1) as voyage,
        pytest.raises(VoyageError, match="after 1 attempts"),
    ):
        voyage.embed(["a"], "voyage-4", "query")
    assert waits == []
