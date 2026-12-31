"""Call the Voyage models: embeddings and reranking.

WHAT: `embed` turns texts into vectors; `rerank` scores documents for a question.
WHY:  In v1, 22 of 27 batches hit the rate limit and the script still reported success.
HOW:  Space the calls so that the limit is not reached. If it still is, wait a full
      minute and try again, then give up loudly. Check that
      every text got exactly one answer. Each call goes through the spending ledger.
MATH: pause after a call = 60 * max(tokens / tokens per minute, 1 / calls per minute)
DOCS: https://docs.voyageai.com/reference/embeddings-api
      https://docs.voyageai.com/reference/reranker-api
"""

import logging
import time
from collections.abc import Sequence
from types import TracebackType
from typing import Any, Literal, Self

import httpx
import numpy as np
from numpy.typing import NDArray

from aerolex.config import Settings
from aerolex.spending import Ledger

logger = logging.getLogger(__name__)

API_URL = "https://api.voyageai.com/v1"
MAX_ATTEMPTS = 8
RATE_LIMIT_WAIT = 65.0  # the limits are per minute
TEMPORARY_ERRORS = {500, 502, 503, 504}

type Vectors = NDArray[np.float32]


class VoyageError(RuntimeError):
    """Raised when Voyage does not give a complete answer."""


def open_voyage(settings: Settings, *, attempts: int = MAX_ATTEMPTS) -> "Voyage":
    """Return a client with the key, the spending limit and the speed from the settings.

    Use one attempt when a person is waiting for the answer.
    """
    return Voyage(
        settings.voyage_api_key.get_secret_value(),
        Ledger(settings.spending_limit_usd),
        tokens_per_minute=settings.voyage_tokens_per_minute,
        calls_per_minute=settings.voyage_calls_per_minute,
        attempts=attempts,
    )


class Voyage:
    """A small client for the two endpoints we use."""

    def __init__(
        self,
        api_key: str,
        ledger: Ledger,
        transport: httpx.BaseTransport | None = None,
        *,
        tokens_per_minute: int = 10_000,
        calls_per_minute: int = 3,
        attempts: int = MAX_ATTEMPTS,
    ) -> None:
        self.ledger = ledger
        self.tokens_per_minute = tokens_per_minute
        self.calls_per_minute = calls_per_minute
        self.attempts = attempts
        self._next_call = 0.0
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"}, timeout=120, transport=transport
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._client.close()

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """Send one request, waiting when the problem is temporary."""
        self.ledger.check(body["model"])
        for attempt in range(1, self.attempts + 1):
            if (pause := self._next_call - time.monotonic()) > 0:
                time.sleep(pause)
            try:
                response = self._client.post(f"{API_URL}/{path}", json=body)
            except httpx.TransportError as error:
                problem, wait = type(error).__name__, 2.0**attempt
            else:
                if response.is_success:
                    answer: dict[str, Any] = response.json()
                    tokens = answer["usage"]["total_tokens"]
                    self.ledger.add(body["model"], tokens)
                    minutes = max(tokens / self.tokens_per_minute, 1 / self.calls_per_minute)
                    self._next_call = time.monotonic() + 60 * minutes
                    return answer
                problem = f"status {response.status_code}: {response.text[:300]}"
                if response.status_code == 429:
                    wait = RATE_LIMIT_WAIT
                elif response.status_code in TEMPORARY_ERRORS:
                    wait = 2.0**attempt
                else:
                    raise VoyageError(problem)
            logger.warning("Voyage attempt %d: %s", attempt, problem)
            if attempt < self.attempts:
                time.sleep(wait)
        raise VoyageError(f"gave up after {self.attempts} attempts: {problem}")

    def embed(
        self, texts: Sequence[str], model: str, input_type: Literal["query", "document"]
    ) -> Vectors:
        """Return one vector of length 1 per text, in the same order."""
        body = {
            "input": list(texts),
            "model": model,
            "input_type": input_type,
            "truncation": False,  # a text that is too long must fail, not be cut silently
        }
        data = sorted(self._post("embeddings", body)["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise VoyageError(f"asked for {len(texts)} vectors, got {len(data)}")
        vectors = np.array([item["embedding"] for item in data], dtype=np.float32)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(lengths > 0):
            raise VoyageError("a vector is empty")
        result: Vectors = vectors / lengths
        return result

    def rerank(self, question: str, documents: Sequence[str], model: str) -> list[float]:
        """Return one score per document, in the same order."""
        body = {
            "query": question,
            "documents": list(documents),
            "model": model,
            "truncation": False,
        }
        scores = {
            item["index"]: float(item["relevance_score"])
            for item in self._post("rerank", body)["data"]
        }
        if sorted(scores) != list(range(len(documents))):
            raise VoyageError(f"asked for {len(documents)} scores, got {len(scores)}")
        return [scores[index] for index in range(len(documents))]
