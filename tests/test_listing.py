"""Tests for the AD listing, using a simulated server instead of the internet.

WHAT: Checks completeness, retries, permanent errors and safe saving.
WHY:  v1 lost most of its data and still reported success.
HOW:  httpx.MockTransport returns answers that each test prepares in advance.
DOCS: https://www.python-httpx.org/advanced/transports/#mock-transports
"""

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from aerolex.ads import listing
from aerolex.ads.listing import IncompleteListingError, Listing, fetch_listing, save_listing

FILTERS = {"conditions[publication_date][year]": "2026"}


def answer(count: int, *numbers: str) -> httpx.Response:
    """Build a server answer that promises `count` and contains these documents."""
    empty = dict.fromkeys(listing.RuleDocument.model_fields)
    documents = [
        empty | {"document_number": number, "title": "Demo", "publication_date": "2026-01-02"}
        for number in numbers
    ]
    return httpx.Response(200, json={"count": count, "results": documents})


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the waiting times instead of really waiting."""
    recorded: list[float] = []
    monkeypatch.setattr(listing.time, "sleep", recorded.append)
    return recorded


@pytest.fixture
def fetch(waits: list[float]) -> Callable[..., Listing]:
    """Return a function that runs one search against prepared answers."""

    def run(*answers: httpx.Response | Exception) -> Listing:
        remaining = iter(answers)

        def server(request: httpx.Request) -> httpx.Response:
            reply = next(remaining)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with httpx.Client(transport=httpx.MockTransport(server)) as client:
            return fetch_listing(client, FILTERS)

    return run


def test_complete_answer_is_accepted(fetch: Callable[..., Listing]) -> None:
    result = fetch(answer(2, "2026-1", "2026-2"))

    assert [document.document_number for document in result.documents] == ["2026-1", "2026-2"]
    assert result.filters == FILTERS


@pytest.mark.parametrize("numbers", [["2026-1"], ["2026-1", "2026-1"], []])
def test_missing_or_repeated_document_stops_the_run(
    fetch: Callable[..., Listing], numbers: list[str]
) -> None:
    with pytest.raises(IncompleteListingError):
        fetch(answer(2, *numbers))


@pytest.mark.parametrize(
    "problem", [httpx.Response(429), httpx.Response(503), httpx.ReadTimeout("slow")]
)
def test_temporary_problem_is_retried(
    fetch: Callable[..., Listing], waits: list[float], problem: httpx.Response | Exception
) -> None:
    result = fetch(problem, problem, answer(1, "2026-1"))

    assert len(result.documents) == 1
    assert waits == [2, 4]


def test_retries_end_with_an_error(fetch: Callable[..., Listing], waits: list[float]) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        fetch(*[httpx.Response(429)] * listing.MAX_ATTEMPTS)

    assert waits == [2, 4, 8]


@pytest.mark.parametrize("status", [404, 302])
def test_permanent_problem_is_not_retried(
    fetch: Callable[..., Listing], waits: list[float], status: int
) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        fetch(httpx.Response(status))

    assert waits == []


def test_saved_file_can_be_read_back(fetch: Callable[..., Listing], tmp_path: Path) -> None:
    result = fetch(answer(1, "2026-1"))
    path = tmp_path / "new_folder" / "rules_2026.json"

    save_listing(result, path)

    assert Listing.model_validate_json(path.read_text(encoding="utf-8")) == result
    assert list(path.parent.iterdir()) == [path]
    