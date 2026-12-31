"""Create a made-up demo fleet, and the answer key to test AeroLex with.

WHAT: 32 aircraft with invented records, checked against six real ADs.
WHY:  Maintenance records are private to each airline. The demo fleet also contains
      difficult cases on purpose, for which we know the right answer.
HOW:  Choose the answer first, then write records that lead to it. The answers do not
      come from the rules engine, so they can show that the engine is wrong.
      24 aircraft have one planted difficulty each; 8 are ordinary.
MATH: 32 aircraft x 6 ADs = 192 answers; the same seed always gives the same fleet
DOCS: https://docs.python.org/3/library/random.html#random.Random

Limit: for AD 2023-05-06 only the programme revision in (g) is checked, not the
repeated tasks that the revised programme then asks for.

Everything here is SYNTHETIC. Only the ADs, the model names and the part numbers
quoted from an AD are real. Run: python -m aerolex.fleet.synthetic
"""

import csv
import io
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from random import Random
from typing import Any

from pydantic import BaseModel, ConfigDict

from aerolex.ads.listing import write_safely
from aerolex.fleet.records import AdWork, AircraftRecord, Defect, Inspection, InstalledPart
from aerolex.provenance import Provenance

logger = logging.getLogger(__name__)

SEED = 7
AS_OF = date(2026, 12, 31)  # fixed, so that "overdue" does not change from day to day
FLEET_PATH = Path("data/processed/fleet/synthetic.jsonl")
ANSWERS_PATH = Path("evals/datasets/synthetic_fleet_answers.csv")

RUDDER = "2024-03-04"  # certificate issued on or before 20 December 2023
BONDING = "2021-09-08"  # 737-8 and -9, lines 7399 to 8082, certificate by 9 April 2021
OXYGEN_SENSOR = "2023-05-06"  # certificate by 1 April 2021, or one of three line numbers
BEARING = "2023-07-11"  # engine part, by part number and a serial list we do not have
PRESSURE_SWITCH = "2022-24-09"  # repeat a test every 2,000 flight hours
FLIGHT_MANUAL = "2026-14-11"  # replaced 2026-13-05, which replaced 2026-04-05
ADS = (RUDDER, BONDING, OXYGEN_SENSOR, BEARING, PRESSURE_SWITCH, FLIGHT_MANUAL)

# Worked out by hand from each AD. The rules engine must find the same dates itself.
DUE = {
    RUDDER: date(2024, 3, 13),  # (g): 30 days after 12 February 2024
    BONDING: date(2021, 4, 30),  # (g): before further flight
    OXYGEN_SENSOR: date(2023, 7, 9),  # (g): 60 days after 10 May 2023
    FLIGHT_MANUAL: date(2026, 8, 15),  # (h): 30 days after 16 July 2026
}
DONE_FROM = {
    RUDDER: date(2024, 2, 12),
    BONDING: date(2021, 4, 30),
    OXYGEN_SENSOR: date(2023, 5, 10),
    FLIGHT_MANUAL: date(2026, 7, 16),
}
TEST_INTERVAL = 2000  # flight hours, AD 2022-24-09 paragraph (g)(1)

SWITCH_PART = "214C50-2"  # quoted from AD 2022-24-09
HOUSING_PART = "2542M54G01"  # quoted from AD 2023-07-11
SWITCHES = ("cabin altitude pressure switch 1", "cabin altitude pressure switch 2")
HOUSINGS = ("engine 1 No. 3 bearing housing", "engine 2 No. 3 bearing housing")
RUDDER_MESSAGE = "Boeing Multi Operator Message MOM-MOM-23-0993-01B"
LISTED_LINES = (7668, 7678, 7915)  # AD 2023-05-06 paragraph (c)(2)


class Applies(StrEnum):
    """Does the AD apply to this aircraft?"""

    YES = "applicable"
    NO = "not applicable"
    UNKNOWN = "unknown"


class WorkState(StrEnum):
    """Is the work of the AD done?"""

    DONE = "done"
    NOT_DUE = "not due yet"
    OVERDUE = "overdue"  # the limit has passed and no accepted record shows the work
    NOT_NEEDED = "not needed"
    UNKNOWN = "unknown"


class Answer(BaseModel):
    """The right answer for one aircraft and one AD."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    aircraft_id: str
    ad_number: str
    applies: Applies
    work: WorkState
    due_date: date | None = None
    due_hours: int | None = None
    case: str  # the difficulty planted in this aircraft, or "ordinary"
    decides: bool  # True if that difficulty is what this answer tests
    reason: str


@dataclass(frozen=True)
class Era:
    """A delivery period. Dates and line numbers are plausible, not real."""

    name: str
    dates: tuple[date, date]
    lines: tuple[int, int]
    applicable: tuple[str, ...]  # which of the three date-based ADs apply


EARLY = Era("early", (date(2017, 7, 1), date(2019, 2, 28)), (6000, 7398), (OXYGEN_SENSOR, RUDDER))
MIDDLE = Era(
    "middle",
    (date(2020, 12, 1), date(2021, 3, 25)),
    (7410, 8050),
    (BONDING, OXYGEN_SENSOR, RUDDER),
)
LATER = Era("later", (date(2021, 6, 1), date(2023, 11, 30)), (8083, 8700), (RUDDER,))
NEWEST = Era("newest", (date(2024, 2, 1), date(2026, 4, 30)), (8750, 9400), ())
ERAS = (EARLY, MIDDLE, LATER, NEWEST)


@dataclass
class Draft:
    """An aircraft while it is being invented, together with its answers."""

    aircraft_id: str
    rng: Random
    era: Era
    case: str
    model: str | None = "737-8"
    engine: str | None = "LEAP-1B28"
    line: int | None = 0
    original: date | None = None
    latest: date | None = None
    hours: int | None = 0
    hours_per_day: float = 0.0
    parts: list[InstalledPart] = field(default_factory=list)
    work: dict[str, AdWork] = field(default_factory=dict)
    records_available: bool = True
    defects: list[Defect] = field(default_factory=list)
    answers: dict[str, Answer] = field(default_factory=dict)

    def expect(
        self,
        ad: str,
        applies: Applies,
        work: WorkState,
        reason: str,
        *,
        due_date: date | None = None,
        due_hours: int | None = None,
        decides: bool = True,
    ) -> None:
        """Write the answer for one AD, and remove any record of work for it."""
        self.work.pop(ad, None)
        self.answers[ad] = Answer(
            aircraft_id=self.aircraft_id,
            ad_number=ad,
            applies=applies,
            work=work,
            due_date=due_date,
            due_hours=due_hours,
            case=self.case,
            decides=decides,
            reason=reason,
        )

    def not_applicable(self, ad: str, reason: str, *, decides: bool = True) -> None:
        """The AD does not cover this aircraft."""
        self.expect(ad, Applies.NO, WorkState.NOT_NEEDED, reason, decides=decides)

    def unknown(self, ad: str, reason: str) -> None:
        """A missing fact makes it impossible to say whether the AD applies."""
        self.expect(ad, Applies.UNKNOWN, WorkState.UNKNOWN, reason)

    def complied(self, ad: str, reason: str, *, decides: bool = True) -> None:
        """The AD applies and was done in time."""
        self.expect(ad, Applies.YES, WorkState.DONE, reason, due_date=DUE[ad], decides=decides)
        window = (DUE[ad] - DONE_FROM[ad]).days
        self.work[ad] = AdWork(
            ad_number=ad,
            paragraphs=("g", "h") if ad == FLIGHT_MANUAL else ("g",),
            done_on=DONE_FROM[ad] + timedelta(days=self.rng.randint(0, window)),
            flight_hours=None,
            document=RUDDER_MESSAGE if ad == RUDDER else None,
        )

    def certified(self, day: date) -> None:
        """Move the first certificate, and with it the parts and the flight hours."""
        assert self.original is not None and self.hours is not None
        extra = round((self.original - day).days * self.hours_per_day)
        self.parts = [
            part.model_copy(update={"installed_on": day})
            if part.installed_on == self.original
            else part
            for part in self.parts
        ]
        self.original = self.latest = day
        self.hours += extra
        test = self.work[PRESSURE_SWITCH]
        answer = self.answers[PRESSURE_SWITCH]
        assert test.flight_hours is not None and answer.due_hours is not None
        self.work[PRESSURE_SWITCH] = test.model_copy(
            update={"flight_hours": test.flight_hours + extra}
        )
        self.answers[PRESSURE_SWITCH] = answer.model_copy(
            update={"due_hours": answer.due_hours + extra}
        )

    def tested(self, hours_ago: int) -> None:
        """Record the last test of the pressure switches."""
        assert self.hours is not None
        at = self.hours - hours_ago
        self.work[PRESSURE_SWITCH] = AdWork(
            ad_number=PRESSURE_SWITCH,
            paragraphs=("g",),
            done_on=AS_OF - timedelta(days=round(hours_ago / self.hours_per_day)),
            flight_hours=at,
            document=None,
        )

    def replace_part(self, position: str, **changes: Any) -> None:
        """Change what is recorded for one position."""
        self.parts = [
            part.model_copy(update=changes) if part.position == position else part
            for part in self.parts
        ]


def _ordinary(aircraft_id: str, era: Era, case: str, rng: Random, used_lines: set[int]) -> Draft:
    """Invent an aircraft with complete records and all work done."""
    draft = Draft(aircraft_id, rng, era, case)
    # The same fraction for both, so that a later aircraft also has a higher line number.
    progress = rng.random()
    first, last = era.dates
    draft.original = draft.latest = first + timedelta(days=round((last - first).days * progress))
    low, high = era.lines
    draft.line = low + round((high - low) * progress)
    while draft.line in used_lines or draft.line in LISTED_LINES:
        draft.line += 1
    used_lines.add(draft.line)

    draft.hours_per_day = rng.uniform(7, 10)
    draft.hours = round((AS_OF - draft.original).days * draft.hours_per_day)
    draft.parts = [
        InstalledPart(
            position=position,
            part_number=part_number,
            serial_number=f"DEMO-{rng.randrange(10**6):06d}",
            installed_on=draft.original,
        )
        for position, part_number in (
            *((position, SWITCH_PART) for position in SWITCHES),
            *((position, "DEMO-HOUSING-B") for position in HOUSINGS),
        )
    ]

    for ad in (RUDDER, BONDING, OXYGEN_SENSOR):
        if ad in era.applicable:
            draft.complied(ad, "covered by paragraph (c); done in time", decides=False)
        else:
            draft.not_applicable(ad, "outside the dates or lines in (c)", decides=False)
    draft.complied(FLIGHT_MANUAL, "all 737-8 family; done in time", decides=False)
    draft.not_applicable(BEARING, "both engines have another part number", decides=False)

    if draft.hours > TEST_INTERVAL:
        hours_ago = rng.randint(100, 1500)
        due = max(draft.hours - hours_ago + TEST_INTERVAL, TEST_INTERVAL)
        reason = "last test plus 2,000 flight hours"
    else:
        hours_ago, due, reason = None, TEST_INTERVAL, "first test by 2,000 total flight hours"
    draft.expect(
        PRESSURE_SWITCH,
        Applies.YES,
        WorkState.NOT_DUE,
        reason,
        due_hours=due,
        decides=False,
    )
    if hours_ago is not None:
        draft.tested(hours_ago)
    return draft


# --- The planted difficulties. Each one changes the records and states the answer. ---


def _overdue(d: Draft) -> None:
    d.expect(
        RUDDER,
        Applies.YES,
        WorkState.OVERDUE,
        "no record of the inspection in (g)",
        due_date=DUE[RUDDER],
    )


def _old_ad(d: Draft) -> None:
    d.expect(
        FLIGHT_MANUAL,
        Applies.YES,
        WorkState.OVERDUE,
        "work was done under 2026-13-05; the AD that replaced it corrects appendix 5",
        due_date=DUE[FLIGHT_MANUAL],
    )
    d.work[FLIGHT_MANUAL] = AdWork(
        ad_number="2026-13-05",
        paragraphs=("g", "h"),
        done_on=date(2026, 7, 9),
        flight_hours=None,
        document=None,
    )


def _missing_part_number(d: Draft) -> None:
    d.replace_part(HOUSINGS[1], part_number=None)
    d.unknown(BEARING, "part number missing on engine 2")


def _swapped_part(d: Draft) -> None:
    swapped_on = date(2024, 9, 14)
    d.replace_part(HOUSINGS[0], part_number=HOUSING_PART, removed_on=swapped_on)
    d.parts.append(
        InstalledPart(
            position=HOUSINGS[0],
            part_number="DEMO-HOUSING-B",
            serial_number="DEMO-900001",
            installed_on=swapped_on,
        )
    )
    d.not_applicable(BEARING, "the part named in (c) was removed on 2024-09-14")


def _serial_list_missing(d: Draft) -> None:
    d.replace_part(HOUSINGS[0], part_number=HOUSING_PART)
    d.unknown(BEARING, "part number matches; the serial list is in a CFM bulletin we do not have")


def _no_certificate_date(d: Draft) -> None:
    d.original = d.latest = None
    for ad in (RUDDER, BONDING, OXYGEN_SENSOR):
        d.unknown(ad, "certificate date missing")


def _only_later_certificate(d: Draft) -> None:
    d.original, d.latest = None, date(2024, 5, 10)
    for ad in (RUDDER, OXYGEN_SENSOR):
        d.unknown(ad, "certificate of 2024-05-10 may not be the original one")
    d.not_applicable(BONDING, "line number is outside 7399 to 8082, whatever the date")


def _last_day(d: Draft) -> None:
    d.certified(date(2023, 12, 20))
    d.complied(RUDDER, '"on or before December 20, 2023" includes that day')


def _one_day_later(d: Draft) -> None:
    d.certified(date(2023, 12, 21))
    d.not_applicable(RUDDER, "certificate issued one day after the limit")


def _listed_line(d: Draft) -> None:
    d.line = LISTED_LINES[0]
    d.certified(date(2021, 6, 15))
    d.complied(OXYGEN_SENSOR, "named by line number in (c)(2), although the date is too late")
    d.not_applicable(BONDING, "line number is in the range, but the certificate is too late")


def _no_line_number(d: Draft) -> None:
    d.line = None
    d.unknown(BONDING, "line number missing")
    d.complied(OXYGEN_SENSOR, "the date alone is enough under (c)(1)")


def _both_limits(d: Draft) -> None:
    d.line = 8082
    d.certified(date(2021, 4, 9))
    d.complied(BONDING, "last line number and last date are both included")
    d.not_applicable(OXYGEN_SENSOR, "certificate after 2021-04-01 and line number not listed")


def _model_8200(d: Draft) -> None:
    d.model = "737-8200"
    d.not_applicable(BONDING, "(c) names the 737-8 and 737-9, not the 737-8200")


def _model_800(d: Draft) -> None:
    d.model, d.engine, d.line = "737-800", "CFM56-7B26", 5900
    d.certified(date(2016, 5, 12))
    d.parts = [part for part in d.parts if part.position in SWITCHES]
    for ad in (RUDDER, BONDING, OXYGEN_SENSOR, FLIGHT_MANUAL):
        d.not_applicable(ad, "the 737-800 is a different model from the 737-8")
    d.not_applicable(BEARING, "the AD covers LEAP-1B engines only")


def _no_ad_records(d: Draft) -> None:
    d.records_available = False
    for ad, answer in list(d.answers.items()):
        if answer.applies is Applies.YES:
            d.expect(
                ad,
                Applies.YES,
                WorkState.UNKNOWN,
                "AD records are not available",
                due_date=answer.due_date,
            )


def _test_overdue(d: Draft) -> None:
    assert d.hours is not None
    d.expect(
        PRESSURE_SWITCH,
        Applies.YES,
        WorkState.OVERDUE,
        "last test was 2,350 flight hours ago",
        due_hours=d.hours - 350,
    )
    d.tested(2350)


def _test_exactly_due(d: Draft) -> None:
    d.expect(
        PRESSURE_SWITCH,
        Applies.YES,
        WorkState.NOT_DUE,
        '"not to exceed 2,000 flight hours" includes 2,000',
        due_hours=d.hours,
    )
    d.tested(TEST_INTERVAL)


def _switch_swapped(d: Draft) -> None:
    swapped_on = AS_OF - timedelta(days=10)
    d.replace_part(SWITCHES[1], removed_on=swapped_on)
    d.parts.append(
        InstalledPart(
            position=SWITCHES[1],
            part_number=SWITCH_PART,
            serial_number="DEMO-900002",
            installed_on=swapped_on,
        )
    )
    d.expect(
        PRESSURE_SWITCH,
        Applies.YES,
        WorkState.UNKNOWN,
        "switch 2 was installed after the last test; no test of it is recorded",
    )
    d.tested(400)


def _switch_no_part_number(d: Draft) -> None:
    d.replace_part(SWITCHES[0], part_number=None)
    d.expect(
        PRESSURE_SWITCH,
        Applies.YES,
        WorkState.UNKNOWN,
        "part number of switch 1 missing and no test recorded",
    )


def _switch_other_part(d: Draft) -> None:
    for position in SWITCHES:
        d.replace_part(position, part_number="DEMO-SWITCH-B")
    d.expect(
        PRESSURE_SWITCH,
        Applies.YES,
        WorkState.NOT_NEEDED,
        "(c) covers the aircraft, but (g) only tests part number 214C50-2",
    )


def _no_flight_hours(d: Draft) -> None:
    due = d.answers[PRESSURE_SWITCH].due_hours
    test = d.work[PRESSURE_SWITCH]
    d.hours = None
    d.expect(
        PRESSURE_SWITCH,
        Applies.YES,
        WorkState.UNKNOWN,
        "the limit is known, but not the present flight hours",
        due_hours=due,
    )
    d.work[PRESSURE_SWITCH] = test


def _early_with_credit(d: Draft) -> None:
    d.complied(RUDDER, "done before the AD with the Boeing message that (i) accepts")
    d.work[RUDDER] = d.work[RUDDER].model_copy(update={"done_on": date(2024, 1, 15)})


def _early_without_document(d: Draft) -> None:
    d.expect(
        RUDDER,
        Applies.YES,
        WorkState.UNKNOWN,
        "done before the AD, but the record does not name the document that (i) requires",
        due_date=DUE[RUDDER],
    )
    d.work[RUDDER] = AdWork(
        ad_number=RUDDER,
        paragraphs=("g",),
        done_on=date(2024, 1, 15),
        flight_hours=None,
        document=None,
    )


def _open_defect(d: Draft) -> None:
    d.complied(RUDDER, "")
    work = d.work[RUDDER]
    d.expect(
        RUDDER,
        Applies.YES,
        WorkState.OVERDUE,
        "inspected, but a missing bolt was found; (h) requires repair before further flight",
        due_date=DUE[RUDDER],
    )
    d.work[RUDDER] = work
    d.defects.append(
        Defect(
            description="Aft rudder quadrant: one bolt missing",
            reported_on=work.done_on,
            closed_on=None,
            ad_number=RUDDER,
        )
    )


HARD_CASES: tuple[tuple[str, Era, Callable[[Draft], None]], ...] = (
    ("overdue AD", LATER, _overdue),
    ("work done under a replaced AD", EARLY, _old_ad),
    ("missing part number", LATER, _missing_part_number),
    ("swapped part", EARLY, _swapped_part),
    ("serial list not available", LATER, _serial_list_missing),
    ("certificate date missing", MIDDLE, _no_certificate_date),
    ("only a later certificate known", LATER, _only_later_certificate),
    ("certificate on the last day", LATER, _last_day),
    ("certificate one day too late", LATER, _one_day_later),
    ("listed by line number", LATER, _listed_line),
    ("line number missing", MIDDLE, _no_line_number),
    ("on both limits", MIDDLE, _both_limits),
    ("737-8200", MIDDLE, _model_8200),
    ("737-800", EARLY, _model_800),
    ("AD records not available", MIDDLE, _no_ad_records),
    ("test overdue", EARLY, _test_overdue),
    ("test exactly at the limit", EARLY, _test_exactly_due),
    ("switch swapped after the test", LATER, _switch_swapped),
    ("switch part number missing", LATER, _switch_no_part_number),
    ("switch with another part number", LATER, _switch_other_part),
    ("flight hours missing", MIDDLE, _no_flight_hours),
    ("done early, accepted document", LATER, _early_with_credit),
    ("done early, document not named", LATER, _early_without_document),
    ("defect still open", MIDDLE, _open_defect),
)


def _finish(draft: Draft, seed: int) -> AircraftRecord:
    """Turn a draft into a record in which every fact is labelled synthetic."""

    def label(value: Any) -> dict[str, Any]:
        return {
            "value": value,
            "provenance": Provenance.SYNTHETIC,
            "source": f"AeroLex demo generator, seed {seed}",
            "as_of": AS_OF,
        }

    check = Inspection(name="A-check", done_on=AS_OF - timedelta(days=draft.rng.randint(5, 90)))
    work = sorted(draft.work.values(), key=lambda item: item.done_on)
    return AircraftRecord.model_validate(
        {
            "aircraft_id": draft.aircraft_id,
            "model": label(draft.model),
            "serial_number": label(draft.aircraft_id.replace("DEMO", "DEMO-SN")),
            "line_number": label(draft.line),
            "engine_model": label(draft.engine),
            "original_certificate_date": label(draft.original),
            "latest_certificate_date": label(draft.latest),
            "flight_hours": label(draft.hours),
            "flight_cycles": label(None if draft.hours is None else round(draft.hours / 2.4)),
            "parts": [label(part) for part in draft.parts],
            "ad_work": [label(item) for item in work] if draft.records_available else None,
            "inspections": [label(check)],
            "defects": [label(defect) for defect in draft.defects],
        }
    )


def make_fleet(seed: int = SEED) -> tuple[tuple[AircraftRecord, ...], tuple[Answer, ...]]:
    """Return the demo fleet and its answer key. The same seed gives the same result."""
    rng = Random(seed)
    plan = [*HARD_CASES, *(("ordinary", era, None) for era in ERAS for _ in range(2))]
    rng.shuffle(plan)  # so that the ID does not give the case away

    fleet: list[AircraftRecord] = []
    answers: list[Answer] = []
    used_lines: set[int] = set()
    for number, (case, era, plant) in enumerate(plan, start=1):
        draft = _ordinary(f"DEMO-{number:03d}", era, case, rng, used_lines)
        if plant:
            plant(draft)
        fleet.append(_finish(draft, seed))
        answers.extend(draft.answers[ad] for ad in ADS)
    return tuple(fleet), tuple(answers)


class SyntheticFleetSource:
    """The demo fleet, without its answers."""

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed

    def load(self) -> tuple[AircraftRecord, ...]:
        """Return every demo aircraft."""
        return make_fleet(self.seed)[0]


def answers_csv(answers: tuple[Answer, ...]) -> str:
    """Write the answer key as CSV text."""
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(Answer.model_fields), lineterminator="\n")
    writer.writeheader()
    writer.writerows(answer.model_dump(mode="json") for answer in answers)
    return text.getvalue()


def main() -> None:
    """Create the fleet, save it and its answer key, and report what is in them."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    fleet, answers = make_fleet()
    write_safely(FLEET_PATH, "".join(a.model_dump_json() + "\n" for a in fleet).encode())
    write_safely(ANSWERS_PATH, answers_csv(answers).encode())
    logger.info("SYNTHETIC fleet: %d aircraft, %d answers", len(fleet), len(answers))
    for name, counts in (
        ("AD applies", Counter(a.applies.value for a in answers)),
        ("Work", Counter(a.work.value for a in answers)),
    ):
        logger.info("%s: %s", name, ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
