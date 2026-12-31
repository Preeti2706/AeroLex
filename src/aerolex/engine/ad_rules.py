"""Six ADs written as rules that code can check.

WHAT: For each AD: whom it applies to, what must be done and by when.
WHY:  The engine needs exact numbers and dates. Until an LLM extracts them (Phase 7),
      they are written by hand; later they show how well the LLM does.
HOW:  Every condition and limit carries the exact words of the AD. `check_rules`
      compares those words with the downloaded AD, and refuses a replaced AD.
MATH: due date = start date + days
DOCS: https://www.ecfr.gov/current/title-14/chapter-I/subchapter-C/part-39
"""

import re
from collections.abc import Iterable
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aerolex.ads.build import AdRecord
from aerolex.ads.versions import AdState, State
from aerolex.engine.conditions import (
    AllOf,
    AnyOf,
    CertificateBy,
    Condition,
    EngineIs,
    LineNumberIn,
    ModelIs,
    PartInstalled,
    Quote,
    quotes_in,
)
from aerolex.text import plain_dashes


class RuleError(ValueError):
    """Raised when a rule does not match the AD it was written from."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OneTimeTask(_Frozen):
    """Work that is done once, by a date."""

    kind: Literal["once"] = "once"
    paragraphs: tuple[str, ...]  # a record must cover all of these
    start: date
    days: int  # 0 means "before further flight"
    quotes: tuple[Quote, ...]
    # Work done before the AD counts only if the AD says so and names the document.
    credit_document: str | None = None
    credit_quote: Quote | None = None
    # What the AD requires when the work finds a fault.
    fault_quote: Quote | None = None

    @property
    def due(self) -> date:
        """The last day on which the work can be done."""
        return self.start + timedelta(days=self.days)


class RepeatedTest(_Frozen):
    """A test of a part that is repeated after a number of flight hours."""

    kind: Literal["repeat"] = "repeat"
    paragraphs: tuple[str, ...]
    position: str
    part_number: str
    places: int
    interval_hours: int
    first_by_hours: int
    not_before: date  # no aircraft is late until this day has passed
    quotes: tuple[Quote, ...]


class AdRule(_Frozen):
    """One AD as conditions and tasks."""

    ad_number: str
    document_number: str
    effective: date
    effective_quote: Quote
    earlier_ads: tuple[str, ...] = ()  # the ADs it replaced; their records are recognised
    applies_to: Condition
    task: OneTimeTask | RepeatedTest = Field(discriminator="kind")
    assumptions: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()  # what this rule does not check

    @property
    def url(self) -> str:
        """Link to the official document."""
        return f"https://www.federalregister.gov/d/{self.document_number}"

    def quotes(self) -> list[Quote]:
        """Return every quote this rule depends on."""
        extra = [self.effective_quote, *self.task.quotes]
        if isinstance(self.task, OneTimeTask):
            extra += [q for q in (self.task.credit_quote, self.task.fault_quote) if q]
        return [*quotes_in(self.applies_to), *extra]


def _q(paragraph: str, text: str) -> Quote:
    return Quote(paragraph=paragraph, text=text)


_NEW_737S = ("737-8", "737-9", "737-8200")
_LEAP_1B_QUOTE = (
    "Model LEAP-1B21, LEAP-1B23, LEAP-1B25, LEAP-1B27, LEAP-1B28, LEAP-1B28B1, LEAP-1B28B2, "
    "LEAP-1B28B2C, LEAP-1B28B3, LEAP-1B28BBJ1, and LEAP-1B28BBJ2 engines"
)
_LEAP_1B = tuple(re.findall(r"LEAP-1B\w+", _LEAP_1B_QUOTE))
_ALL_737S_QUOTE = (
    "Model 737-100, -200, -200C, -300, -400, -500, -600, -700, -700C, -800, -900, and -900ER "
    "series airplanes, and Model 737-8, 737-9, and 737-8200 airplanes"
)
_ALL_737S = tuple(f"737{name}" for name in re.findall(r"-\d+[A-Z]*", _ALL_737S_QUOTE))

RULES: tuple[AdRule, ...] = (
    AdRule(
        ad_number="2024-03-04",
        document_number="2024-02930",
        effective=date(2024, 2, 12),
        effective_quote=_q("a", "effective February 12, 2024"),
        applies_to=AllOf(
            conditions=(
                ModelIs(
                    models=_NEW_737S,
                    quote=_q("c", "Model 737-8, 737-8200, and 737-9 airplanes"),
                ),
                CertificateBy(
                    last_day=date(2023, 12, 20),
                    quote=_q("c", "issued on or before December 20, 2023"),
                ),
            )
        ),
        task=OneTimeTask(
            paragraphs=("g",),
            start=date(2024, 2, 12),
            days=30,
            quotes=(_q("g", "Within 30 days after the effective date of this AD"),),
            credit_document="MOM-MOM-23-0993-01B",
            credit_quote=_q(
                "i",
                "performed before the effective date of this AD using Boeing Multi Operator "
                "Message MOM-MOM-23-0993-01B",
            ),
            fault_quote=_q("h", "before further flight"),
        ),
    ),
    AdRule(
        ad_number="2021-09-08",
        document_number="2021-09221",
        effective=date(2021, 4, 30),
        effective_quote=_q("a", "effective April 30, 2021"),
        applies_to=AllOf(
            conditions=(
                ModelIs(
                    models=("737-8", "737-9"),
                    quote=_q("c", "Model 737-8 and 737-9 airplanes"),
                ),
                LineNumberIn(
                    ranges=((7399, 8082),),
                    quote=_q("c", "line numbers 7399 through 8082 inclusive"),
                ),
                CertificateBy(
                    last_day=date(2021, 4, 9), quote=_q("c", "issued on or before April 9, 2021")
                ),
            )
        ),
        task=OneTimeTask(
            paragraphs=("g",),
            start=date(2021, 4, 30),
            days=0,
            quotes=(_q("g", "Before further flight"),),
        ),
    ),
    AdRule(
        ad_number="2023-05-06",
        document_number="2023-07034",
        effective=date(2023, 5, 10),
        effective_quote=_q("a", "effective May 10, 2023"),
        applies_to=AllOf(
            conditions=(
                ModelIs(
                    models=_NEW_737S,
                    quote=_q("c", "Model 737-8, 737-9, and 737-8200 airplanes"),
                ),
                AnyOf(
                    conditions=(
                        CertificateBy(
                            last_day=date(2021, 4, 1),
                            quote=_q("c", "issued on or before April 1, 2021"),
                        ),
                        LineNumberIn(
                            ranges=((7668, 7668), (7678, 7678), (7915, 7915)),
                            quote=_q("c", "line numbers 7668, 7678, and 7915"),
                        ),
                    )
                ),
            )
        ),
        task=OneTimeTask(
            paragraphs=("g",),
            start=date(2023, 5, 10),
            days=60,
            quotes=(_q("g", "Within 60 days after the effective date of this AD"),),
        ),
        limits=("Only the programme revision is checked, not the repeated tasks it adds.",),
    ),
    AdRule(
        ad_number="2023-07-11",
        document_number="2023-09737",
        effective=date(2023, 6, 13),
        effective_quote=_q("a", "effective June 13, 2023"),
        applies_to=AllOf(
            conditions=(
                EngineIs(engines=_LEAP_1B, quote=_q("c", _LEAP_1B_QUOTE)),
                PartInstalled(
                    position="No. 3 bearing housing",
                    part_number="2542M54G01",
                    places=2,
                    serial_list="Table 1 of CFM SB LEAP-1B-72-00-0369-01A-930A-D",
                    quote=_q(
                        "c", "part number 2542M54G01, and serial number identified in Table 1"
                    ),
                ),
            )
        ),
        task=OneTimeTask(
            paragraphs=("g",),
            start=date(2023, 6, 13),
            days=0,
            quotes=(_q("g", "within 50 FCs after the effective date of this AD"),),
        ),
        assumptions=("The aircraft has two engines with one No. 3 bearing housing each.",),
        limits=(
            "AeroLex cannot confirm that this AD applies without the CFM serial number list.",
            "Limits in flight cycles are not calculated.",
        ),
    ),
    AdRule(
        ad_number="2022-24-09",
        document_number="2022-27805",
        effective=date(2023, 1, 26),
        effective_quote=_q("a", "effective January 26, 2023"),
        earlier_ads=("2021-14-20",),
        applies_to=ModelIs(models=_ALL_737S, quote=_q("c", _ALL_737S_QUOTE)),
        task=RepeatedTest(
            paragraphs=("g",),
            position="cabin altitude pressure switch",
            part_number="214C50-2",
            places=2,
            interval_hours=2000,
            first_by_hours=2000,
            not_before=date(2023, 4, 26),
            quotes=(
                _q("g", "At the latest of the times specified"),
                _q("g", "pressure switches having part number 214C50-2"),
                _q("g", "at intervals not to exceed 2,000 flight hours"),
                _q("g", "Prior to the accumulation of 2,000 total flight hours"),
                _q("g", "Within 90 days after the effective date of this AD"),
            ),
        ),
        assumptions=("The aircraft has two cabin altitude pressure switches.",),
    ),
    AdRule(
        ad_number="2026-14-11",
        document_number="2026-14090",
        effective=date(2026, 7, 13),
        effective_quote=_q("a", "effective July 13, 2026"),
        earlier_ads=("2026-13-05", "2026-04-05"),
        applies_to=ModelIs(
            models=_NEW_737S,
            quote=_q("c", "all The Boeing Company Model 737-8, 737-9, and 737-8200"),
        ),
        task=OneTimeTask(
            paragraphs=("g", "h"),
            start=date(2026, 7, 16),
            days=30,
            quotes=(
                _q("g", "Within 30 days after February 24, 2026"),
                _q("h", "Within 30 days after July 16, 2026"),
                _q("h", "with a corrected appendix 5"),
            ),
        ),
        limits=("The due date is that of paragraph (h). Paragraph (g) was due earlier.",),
    ),
)


def check_rules(
    rules: Iterable[AdRule], records: Iterable[AdRecord], states: Iterable[AdState]
) -> None:
    """Stop if a quote is not in the AD, or if the AD has been replaced."""
    documents = {record.document_number: record for record in records}
    state_of = {state.ad_number: state for state in states}
    for rule in rules:
        record = documents.get(rule.document_number)
        if record is None or record.ad is None or record.ad.ad_number != rule.ad_number:
            raise RuleError(f"{rule.ad_number}: not found in document {rule.document_number}")
        text: dict[str, str] = {}
        for item in record.ad.paragraphs:
            words = plain_dashes(" ".join((item.heading, *item.blocks)))
            text[item.letter] = f"{text.get(item.letter, '')} {words}"
        for quote in rule.quotes():
            if plain_dashes(quote.text) not in text.get(quote.paragraph, ""):
                raise RuleError(f"{rule.ad_number} ({quote.paragraph}) does not say: {quote.text}")

        state = state_of.get(rule.ad_number)
        if state is None or state.state not in (State.LATEST, State.AFFECTED):
            raise RuleError(f"{rule.ad_number}: replaced, removed or of unknown state")
        replaced = {number for number, s in state_of.items() if rule.ad_number in s.current_ads} - {
            rule.ad_number
        }
        if missing := replaced - set(rule.earlier_ads):
            raise RuleError(f"{rule.ad_number}: also replaces {', '.join(sorted(missing))}")
