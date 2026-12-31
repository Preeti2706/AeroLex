"""Search the ADs and rules with a question in plain words.

WHAT: Returns the best ADs and rules, their matching passages, and notices.
WHY:  Users know a keyword or a problem, not an AD number. A replaced AD must never be
      shown as if it still applied.
HOW:  An AD number or a section number is looked up directly. Everything else is
      searched by meaning, which won the comparison of 2026-12-31 (see
      experiments/compare_models.py). A model of meaning does not understand codes, so
      passages with the exact part or document number come first. If that service fails, the search uses keywords
      and says so in a notice. A match in a replaced AD leads to the AD that replaced it, and the
      result says so. A number we do not have gives a notice, never silence.
MATH: score of a document = the score of its best passage
DOCS: https://nlp.stanford.edu/IR-book/html/htmledition/okapi-bm25-a-non-binary-model-1.html

Try it: python -m aerolex.search.search "loose bolts rudder"
"""

import logging
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from aerolex.ads.family import COVERAGE_NOTE, FAMILY_PATH, Answer, FamilyDecision, FamilyRecord
from aerolex.ads.versions import STATES_PATH, AdState, State
from aerolex.config import get_settings
from aerolex.search.keywords import KeywordIndex, words
from aerolex.search.passages import Passage, SourceKind, load_passages
from aerolex.search.vectors import Embedder, MeaningIndex, VectorStore
from aerolex.search.voyage import VoyageError, open_voyage
from aerolex.spending import SpendingLimitError
from aerolex.text import plain_dashes

logger = logging.getLogger(__name__)

KEYWORDS_ONLY = (
    "Search by meaning is not available right now, so only keywords were used. "
    "Results can be incomplete."
)

AD_NUMBER = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
SECTION = re.compile(r"\b(?:39|43|91|121)\.\d+a?\b")
# A part or document number: five or more characters, with a digit. Codes in many sources,
# such as 737-8, do not help to choose between them.
CODE = re.compile(r"(?<![\w-])(?=[\w./-]*\d)[a-z0-9][\w./-]{3,}\w(?![\w-])", re.IGNORECASE)
MANY_SOURCES = 5
# Words that say nothing once the number has been looked up.
NUMBER_WORDS = {"ad", "airworthiness", "directive", "section", "cfr", "14", "rule", "about", "show"}


class Hit(BaseModel):
    """One AD or rule that was found."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    kind: SourceKind
    title: str
    url: str
    score: float | None  # None: looked up by its number
    passages: tuple[Passage, ...]  # best first
    found_through: tuple[str, ...] = ()  # replaced ADs that led to this one


class SearchResult(BaseModel):
    """What was found, and what the user must know about it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str
    hits: tuple[Hit, ...]
    notices: tuple[str, ...]


def index_text(passage: Passage) -> str:
    """Return the text to index. This version won on the dev questions."""
    return f"{passage.source} {passage.heading} {passage.text}"


class Search:
    """Search over saved passages."""

    def __init__(
        self,
        passages: Sequence[Passage],
        states: Mapping[str, AdState],
        families: Mapping[str, FamilyDecision],
        meaning: MeaningIndex | None = None,
    ) -> None:
        self.passages = passages
        self.states = states
        self.families = families
        self.meaning = meaning
        self.index = KeywordIndex(index_text(passage) for passage in passages)
        self.by_source: dict[str, list[int]] = defaultdict(list)
        for number, passage in enumerate(passages):
            self.by_source[passage.source].append(number)

    def _ad_notice(self, number: str) -> str | None:
        """Say what a user must know about an AD number, or None if nothing."""
        state = self.states.get(number)
        if state is None:
            return f"AD {number} is not among the ADs AeroLex has read. {COVERAGE_NOTE}"
        if state.state is State.REPLACED:
            later = [self._ad_notice(current) for current in state.current_ads]
            notice = f"AD {number} has been replaced. Now see AD {', '.join(state.current_ads)}."
            return " ".join([notice, *(text for text in later if text)])
        if state.state is State.REMOVED:
            return f"AD {number} has been removed by a later AD. Do not use it."
        family = self.families.get(number)
        if number not in self.by_source and family and family.answer is Answer.NO:
            return (
                f"AD {number} does not concern the 737-8 family ({family.reason}). "
                "AeroLex searches only ADs for that family."
            )
        if number not in self.by_source:
            return f"AD {number} is known, but AeroLex could not read its text."
        return None

    def _look_up(self, question: str) -> tuple[list[tuple[str, str | None]], list[str], str]:
        """Return (source, replaced AD) pairs, notices, and the rest of the question."""
        found: list[tuple[str, str | None]] = []
        notices: list[str] = []
        for number in dict.fromkeys(AD_NUMBER.findall(question)):
            if notice := self._ad_notice(number):
                notices.append(notice)
            state = self.states.get(number)
            if state and state.state is State.REPLACED:
                found += [(current, number) for current in state.current_ads]
            elif state and state.state is not State.REMOVED:
                found.append((number, None))
        for section in dict.fromkeys(SECTION.findall(question)):
            if section in self.by_source:
                found.append((section, None))
            else:
                notices.append(
                    f"AeroLex does not have 14 CFR {section}. It has Parts 39, 43 and 91, and "
                    "the maintenance sections of Part 121."
                )
        rest = SECTION.sub(" ", AD_NUMBER.sub(" ", question))
        return [pair for pair in found if pair[0] in self.by_source], notices, rest

    def _hit(
        self, source: str, scores: Mapping[int, float], score: float | None, through: set[str]
    ) -> Hit:
        numbers = sorted(self.by_source[source], key=lambda n: (-scores.get(n, 0.0), n))
        matching = [n for n in numbers if n in scores] or numbers
        first = self.passages[numbers[0]]
        return Hit(
            source=source,
            kind=first.kind,
            title=first.title,
            url=first.url,
            score=score,
            passages=tuple(self.passages[n] for n in matching[:3]),
            found_through=tuple(sorted(through)),
        )

    def _with_code(self, text: str) -> set[int]:
        """Return the passages that contain a part or document number from the question."""
        found: set[int] = set()
        for code in {match.lower() for match in CODE.findall(text)}:
            exact = re.compile(rf"(?<![\w-]){re.escape(code)}(?![\w-])")
            here = {
                number
                for number, passage in enumerate(self.passages)
                if exact.search(plain_dashes(passage.text).lower())
            }
            if len({self.passages[number].source for number in here}) <= MANY_SOURCES:
                found |= here
        return found

    def _scores(self, text: str, allowed: list[bool], notices: list[str]) -> dict[int, float]:
        """Score the allowed passages by meaning, or by keywords if that is not possible."""
        if self.meaning is not None:
            try:
                scores = self.meaning.scores(text)
            except (VoyageError, SpendingLimitError) as error:
                logger.warning("Search by meaning failed: %s", error)
                notices.append(KEYWORDS_ONLY)
            else:
                exact = self._with_code(text)
                return {i: s + (i in exact) for i, s in enumerate(scores) if allowed[i]}
        return self.index.scores(text, allowed)

    def search(self, question: str, limit: int = 5, kind: SourceKind | None = None) -> SearchResult:
        """Return up to `limit` ADs and rules, the best first."""
        question = plain_dashes(question)
        direct, notices, rest = self._look_up(question)
        scores: dict[int, float] = {}
        if set(words(rest)) - NUMBER_WORDS or not (direct or notices):
            allowed = [kind is None or passage.kind is kind for passage in self.passages]
            scores = self._scores(rest, allowed, notices)

        best: dict[str, float] = {}
        through: dict[str, set[str]] = defaultdict(set)
        for number, score in scores.items():
            passage = self.passages[number]
            sources = passage.current_ads or (passage.source,)
            if passage.state is State.REMOVED:
                continue
            for source in sources:
                if source != passage.source:
                    through[source].add(passage.source)
                best[source] = max(best.get(source, score), score)

        hits = []
        for source, replaced in direct:
            if kind is None or self.passages[self.by_source[source][0]].kind is kind:
                hits.append(self._hit(source, scores, None, {replaced} if replaced else set()))
        done = {hit.source for hit in hits}
        for source in sorted(best, key=lambda s: (-best[s], s)):
            if source not in done:
                hits.append(self._hit(source, scores, best[source], through[source]))
        return SearchResult(question=question, hits=tuple(hits[:limit]), notices=tuple(notices))


def load_search(embedder: Embedder | None = None) -> Search:
    """Build the search from the saved files. Without an embedder it uses keywords only."""
    with STATES_PATH.open(encoding="utf-8") as file:
        states = {item.ad_number: item for item in map(AdState.model_validate_json, file)}
    with FAMILY_PATH.open(encoding="utf-8") as file:
        records = [FamilyRecord.model_validate_json(line) for line in file]
    families = {record.ad_number: record.decision for record in records if record.ad_number}
    passages = load_passages()
    meaning = None
    if embedder is not None:
        meaning = MeaningIndex(passages, VectorStore(get_settings().embedding_model), embedder)
    return Search(passages, states, families, meaning)


def main() -> None:
    """Print the results for the question on the command line."""
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python -m aerolex.search.search "your question"')
    with open_voyage(get_settings(), attempts=1) as voyage:
        result = load_search(voyage).search(" ".join(sys.argv[1:]))
    for notice in result.notices:
        print(f"NOTE: {notice}")
    if not result.hits:
        print("Nothing found.")
    for place, hit in enumerate(result.hits, start=1):
        passage = hit.passages[0]
        name = f"AD {hit.source}" if hit.kind is SourceKind.AD else f"14 CFR {hit.source}"
        score = "by number" if hit.score is None else f"score {hit.score:.2f}"
        print(f"\n{place}. {name} {passage.paragraph} {passage.heading}  [{score}]")
        if hit.found_through:
            print(f"   replaces AD {', '.join(hit.found_through)}")
        if passage.family is Answer.REVIEW:
            print("   depends on installed equipment: check whether it concerns your aircraft")
        print(f"   {' '.join(passage.text.split())[:220]}...")
        print(f"   {hit.url}")


if __name__ == "__main__":
    main()
