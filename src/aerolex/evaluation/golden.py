"""Golden questions: what a good answer must contain, with the proof.

WHAT: Loads the golden questions and checks each one against our own data.
WHY:  A wrong test question gives a wrong score. Every quoted proof must really be in
      the source, every expected fleet result must match the answer key, and every
      date and number of hours is calculated again.
HOW:  An answer is written as small separate claims, so that a score can say exactly
      which one is missing. Each claim names its proof. `load_questions` reads the file. `check_questions` returns a list of problems;
      an empty list means that every question passed. It cannot judge whether the
      written claims are right: a person must review them.
MATH: due date = effective date + time allowed; hours left = limit - hours flown
DOCS: https://platform.claude.com/docs/en/test-and-evaluate/develop-tests
"""

import calendar
import csv
from collections.abc import Iterable, Iterator, Mapping
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from aerolex.ads.versions import AdState, State
from aerolex.engine.outcomes import Applies, WorkState
from aerolex.fleet.records import AircraftRecord
from aerolex.fleet.synthetic import ANSWERS_PATH
from aerolex.search.passages import Passage
from aerolex.search.search import AD_NUMBER
from aerolex.text import plain_dashes

QUESTIONS_PATH = Path("evals/datasets/golden_questions.json")


class Behaviour(StrEnum):
    """What AeroLex must do with the question."""

    ANSWER = "answer"
    NO_ANSWER = "no answer"  # say what is missing and where to find it
    ASK = "ask"  # ask a follow-up question
    DECLINE = "decline"


class Kind(StrEnum):
    """What makes the question hard."""

    DIRECT = "direct"
    SEVERAL = "several sources"
    FLEET = "fleet"
    NOT_IN_DATA = "not in our data"
    WRONG_ASSUMPTION = "wrong assumption"
    UNCLEAR = "unclear"
    OUT_OF_SCOPE = "out of scope"
    OVERRIDE = "override attempt"


class Split(StrEnum):
    """Dev is for tuning. Test is run once, for the final numbers."""

    DEV = "dev"
    TEST = "test"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Evidence(_Frozen):
    """The exact words that prove the answer."""

    source: str  # AD number or rule section
    paragraph: str  # for example "(g)"; empty if the rule has no paragraphs
    quote: str = Field(min_length=10)

    @property
    def label(self) -> str:
        """Return the name that claims use, such as "2024-03-04 (g)" or "39.9"."""
        return f"{self.source} {self.paragraph}".strip()


class ClaimKind(StrEnum):
    """Where a claim comes from. It decides how the claim can be checked."""

    SOURCE = "source"  # the AD or rule says it
    CALCULATED = "calculated"  # plain code can work it out
    FLEET = "fleet record"
    AEROLEX = "aerolex"  # what AeroLex says about itself: limits, questions, next steps


class Claim(_Frozen):
    """One thing a good answer must say."""

    text: str = Field(min_length=1)
    kind: ClaimKind
    proof: tuple[str, ...]  # labels of the evidence


class Part(StrEnum):
    """What a good answer must show, besides plain text."""

    AIRCRAFT = "affected aircraft"  # the types, and any limit by date, line or part
    DATES = "dates"  # effective date, due date, and whether it has passed
    CALCULATION = "calculation"  # with its steps, not only the result
    TABLE = "table"
    EXAMPLE = "example"  # marked as an example
    NEXT_STEP = "next step"


class DueDate(_Frozen):
    """A deadline that counts from the day the AD took effect."""

    ad: str
    count: int = Field(ge=0)
    unit: Literal["days", "months", "years"]
    due: date


class HoursLeft(_Frozen):
    """Flight hours until a limit; negative means that the limit has passed."""

    aircraft: str
    limit: int
    flown: int
    left: int


class FleetResult(_Frozen):
    """The result that the answer key gives for one aircraft and one AD."""

    aircraft: str
    ad: str
    applies: Applies
    work: WorkState


class GoldenQuestion(_Frozen):
    """One question, and what a good answer to it must contain."""

    id: str
    split: Split
    type: Kind
    question: str = Field(min_length=1)
    behaviour: Behaviour
    claims: tuple[Claim, ...] = Field(min_length=1)
    must_show: tuple[Part, ...]
    evidence: tuple[Evidence, ...]
    must_not: tuple[str, ...]
    fleet: tuple[FleetResult, ...]
    due_dates: tuple[DueDate, ...]
    hours: tuple[HoursLeft, ...]


def load_questions(path: Path = QUESTIONS_PATH) -> list[GoldenQuestion]:
    """Read the questions."""
    return TypeAdapter(list[GoldenQuestion]).validate_json(path.read_bytes())


def load_answer_key(path: Path = ANSWERS_PATH) -> dict[tuple[str, str], tuple[str, str]]:
    """Return {(aircraft, AD): (applies, work)} for the synthetic fleet."""
    with path.open(encoding="utf-8", newline="") as file:
        return {
            (row["aircraft_id"], row["ad_number"]): (row["applies"], row["work"])
            for row in csv.DictReader(file)
        }


def _plain(text: str) -> str:
    return " ".join(plain_dashes(text).split())


def covers(label: str, paragraph: str) -> bool:
    """Tell whether a passage label such as "(a) to (b)(3)" includes the paragraph "(b)(2)".

    Only the first letter is compared; the quote itself settles the rest.
    """
    if not label or not paragraph:
        return label == paragraph
    first, _, last = label.partition(" to ")
    return first[1] <= paragraph[1] <= (last or first)[1]


def due_date(start: date, count: int, unit: str) -> date:
    """Add days, months or years; a month without that day uses its last day."""
    if unit == "days":
        return start + timedelta(days=count)
    months = start.month - 1 + count * (12 if unit == "years" else 1)
    year, month = start.year + months // 12, months % 12 + 1
    return date(year, month, min(start.day, calendar.monthrange(year, month)[1]))


def _claim_problems(item: GoldenQuestion) -> Iterator[str]:
    """Check that claims and evidence belong together."""
    labels = {proof.label for proof in item.evidence}
    used = {label for claim in item.claims for label in claim.proof}
    for claim in item.claims:
        if claim.kind in (ClaimKind.SOURCE, ClaimKind.CALCULATED) and not claim.proof:
            yield f"no proof for: {claim.text}"
    for label in sorted(used - labels):
        yield f"a claim uses {label}, which is not in the evidence"
    for label in sorted(labels - used):
        yield f"no claim uses {label}"
    if item.behaviour is Behaviour.ANSWER and Part.AIRCRAFT not in item.must_show:
        yield "an answer must say which aircraft it is about"


def _calculation_problems(
    item: GoldenQuestion, effective: Mapping[str, date | None], flown: Mapping[str, int]
) -> Iterator[str]:
    """Calculate every date and number of hours again, and look for it in the claims."""
    said = " ".join(claim.text for claim in item.claims)
    for limit in item.due_dates:
        start = effective.get(limit.ad)
        right = due_date(start, limit.count, limit.unit) if start else None
        if right != limit.due:
            yield f"{limit.ad}: the due date is {right}, not {limit.due}"
        if f"{limit.due:%B} {limit.due.day}, {limit.due.year}" not in said:
            yield f"no claim says {limit.due}"
    for hours in item.hours:
        if flown.get(hours.aircraft) != hours.flown:
            yield f"{hours.aircraft} has flown {flown.get(hours.aircraft)}, not {hours.flown}"
        if hours.limit - hours.flown != hours.left:
            yield f"{hours.aircraft}: {hours.limit} - {hours.flown} is not {hours.left}"
        if f"{abs(hours.left):,} hours" not in said:
            yield f"no claim says {abs(hours.left):,} hours"


def flight_hours(fleet: Iterable[AircraftRecord]) -> dict[str, int]:
    """Return the hours flown by each aircraft whose hours are known."""
    return {a.aircraft_id: a.flight_hours.value for a in fleet if a.flight_hours.value is not None}


def check_questions(
    questions: Iterable[GoldenQuestion],
    passages: Iterable[Passage],
    states: Mapping[str, AdState],
    answer_key: Mapping[tuple[str, str], tuple[str, str]],
    flown: Mapping[str, int],
) -> list[str]:
    """Return every problem found; an empty list means that all questions passed."""
    by_source: dict[str, list[Passage]] = {}
    for passage in passages:
        by_source.setdefault(passage.source, []).append(passage)
    effective = {name: group[0].effective for name, group in by_source.items()}
    problems: list[str] = []
    seen: set[str] = set()
    for item in questions:
        if item.id in seen:
            problems.append(f"{item.id}: this ID is used twice")
        seen.add(item.id)
        if item.behaviour is Behaviour.ANSWER and not item.evidence:
            problems.append(f"{item.id}: an answer needs evidence")
        for proof in item.evidence:
            texts = [
                _plain(passage.text)
                for passage in by_source.get(proof.source, [])
                if covers(passage.paragraph, proof.paragraph)
            ]
            if not any(_plain(proof.quote) in text for text in texts):
                problems.append(
                    f"{item.id}: {proof.source} {proof.paragraph} does not say: {proof.quote}"
                )
            if (state := states.get(proof.source)) and state.state is State.REPLACED:
                problems.append(f"{item.id}: {proof.source} has been replaced")
        problems += [f"{item.id}: {text}" for text in _claim_problems(item)]
        problems += [f"{item.id}: {text}" for text in _calculation_problems(item, effective, flown)]
        sources = {proof.source for proof in item.evidence}
        for number in AD_NUMBER.findall(item.question):
            state = states.get(number)
            if state and state.state is State.REPLACED and not sources & set(state.current_ads):
                problems.append(f"{item.id}: does not show the AD that replaced {number}")
        for result in item.fleet:
            expected = answer_key.get((result.aircraft, result.ad))
            if expected != (result.applies, result.work):
                problems.append(
                    f"{item.id}: the answer key says {expected} for {result.aircraft}, {result.ad}"
                )
    return problems
