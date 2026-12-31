"""Count what paid calls cost, and stop at the limit.

WHAT: A ledger file with one line per paid call.
WHY:  A loop with a mistake can spend money quickly. The limit must work in code, not
      depend on somebody watching.
HOW:  Check the total before each call and write a line after it. A model without a
      known price is refused. Free tokens are counted at full price, so the total can
      be too high but never too low.
MATH: cost = (input tokens * input price + output tokens * output price) / 1,000,000
DOCS: https://docs.voyageai.com/docs/pricing
      https://platform.claude.com/docs/en/about-claude/pricing
"""

import json
from datetime import UTC, datetime
from pathlib import Path

LEDGER_PATH = Path("data/spending.jsonl")
# US dollars per million tokens (input, output). Read on 2026-12-31.
PRICES: dict[str, tuple[float, float]] = {
    "voyage-4-large": (0.12, 0.0),
    "voyage-4": (0.06, 0.0),
    "voyage-4-lite": (0.02, 0.0),
    "rerank-3": (0.05, 0.0),
    "rerank-3-lite": (0.02, 0.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


class SpendingLimitError(RuntimeError):
    """Raised before a paid call when the limit has been reached."""


class UnknownPriceError(KeyError):
    """Raised for a model whose price we have not looked up."""


class Ledger:
    """The record of paid calls."""

    def __init__(self, limit_usd: float, path: Path = LEDGER_PATH) -> None:
        self.limit_usd = limit_usd
        self.path = path

    def total(self) -> float:
        """Return everything spent so far, in US dollars."""
        if not self.path.exists():
            return 0.0
        with self.path.open(encoding="utf-8") as file:
            return sum(json.loads(line)["usd"] for line in file)

    def check(self, model: str) -> None:
        """Stop if the model has no price or the money is used up."""
        if model not in PRICES:
            raise UnknownPriceError(f"No price known for {model}")
        if (spent := self.total()) >= self.limit_usd:
            raise SpendingLimitError(f"${spent:.2f} of ${self.limit_usd:.2f} is spent")

    def add(self, model: str, input_tokens: int, output_tokens: int = 0) -> float:
        """Record one call and return its cost."""
        input_price, output_price = PRICES[model]
        usd = (input_tokens * input_price + output_tokens * output_price) / 1_000_000
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "usd": usd,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
        return usd
