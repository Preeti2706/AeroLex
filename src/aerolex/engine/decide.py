"""Decide for one aircraft and one AD: does it apply, and is the work done?

WHAT: Returns a `Decision` with the answer, the reasons and the facts it used.
WHY:  This is the core of AeroLex. It is plain code, so the same input always gives the
      same answer and every step can be checked. An LLM only explains the result.
HOW:  First the conditions of the AD, then the records of its work. A gap in the
      records gives "unknown". When several parts are tested, the worst result counts:
      overdue, then unknown, then not due.
MATH: next test due = max(hours at last test + interval, first limit)
DOCS: https://www.ecfr.gov/current/title-14/chapter-I/subchapter-C/part-39
"""

from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict

from aerolex.engine.ad_rules import AdRule, OneTimeTask, RepeatedTest
from aerolex.engine.conditions import Facts, Quote
from aerolex.engine.outcomes import Applies, WorkState
from aerolex.fleet.records import AdWork, AircraftRecord
from aerolex.provenance import Provenance, Sourced, weakest_provenance


class Decision(BaseModel):
    """One answer, with everything needed to check it later."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    aircraft_id: str
    ad_number: str
    document_number: str  # the exact AD text that was used
    url: str
    as_of: date
    applies: Applies
    why_applies: tuple[str, ...]
    work: WorkState
    why_work: tuple[str, ...]
    due_date: date | None
    due_hours: int | None
    quotes: tuple[Quote, ...]
    facts: Mapping[str, Sourced[Any]]
    provenance: Provenance  # the weakest label among the facts
    assumptions: tuple[str, ...]
    limits: tuple[str, ...]


class _Work(BaseModel):
    """The result for the work, before it goes into a Decision."""

    state: WorkState
    reasons: tuple[str, ...]
    due_date: date | None = None
    due_hours: int | None = None


def _records_of(
    aircraft: AircraftRecord, ad_numbers: set[str], day: date, facts: Facts
) -> list[AdWork]:
    """Return the work recorded for these ADs up to this day, and note it as used facts."""
    entries = [
        entry
        for entry in aircraft.ad_work or ()
        if entry.value.ad_number in ad_numbers and entry.value.done_on <= day
    ]
    for entry in entries:
        facts[f"record of AD {entry.value.ad_number}, {entry.value.done_on}"] = entry
    return [entry.value for entry in entries]


def _check_once(
    rule: AdRule, task: OneTimeTask, aircraft: AircraftRecord, day: date, facts: Facts
) -> _Work:
    """Check work that is done once."""

    def result(state: WorkState, reason: str) -> _Work:
        return _Work(state=state, reasons=(reason,), due_date=task.due)

    if aircraft.ad_work is None:
        return result(WorkState.UNKNOWN, "the AD records are not available")
    entries = _records_of(aircraft, {rule.ad_number, *rule.earlier_ads}, day, facts)

    for defect in aircraft.defects:
        if defect.value.ad_number == rule.ad_number and defect.value.closed_on is None:
            facts["open defect"] = defect
            fault = f"open defect: {defect.value.description}"
            if task.fault_quote:
                reason = f'{fault}. ({task.fault_quote.paragraph}) says "{task.fault_quote.text}"'
                return result(WorkState.OVERDUE, reason)
            return result(WorkState.UNKNOWN, f"{fault}. Check what the AD requires")

    current = [entry for entry in entries if entry.ad_number == rule.ad_number]
    accepted, doubtful = [], []
    for entry in current:
        credited = task.credit_document and task.credit_document in (entry.document or "")
        (accepted if entry.done_on >= rule.effective or credited else doubtful).append(entry)

    covered = {paragraph for entry in accepted for paragraph in entry.paragraphs}
    missing = [paragraph for paragraph in task.paragraphs if paragraph not in covered]
    if not missing:
        return result(WorkState.DONE, f"recorded as done on {accepted[-1].done_on}")
    if doubtful:
        needed = task.credit_document or "nothing about earlier work"
        reason = (
            f"done on {doubtful[-1].done_on}, before the AD took effect. The AD accepts "
            f"{needed}, and the record names {doubtful[-1].document or 'no document'}"
        )
        return result(WorkState.UNKNOWN, reason)

    if accepted:
        reason = f"no record for paragraph {', '.join(f'({p})' for p in missing)}"
    elif entries:
        reason = (
            f"the work was recorded under {entries[-1].ad_number}, which {rule.ad_number} "
            "has replaced"
        )
    else:
        reason = "no record of the work"
    return result(WorkState.OVERDUE if day > task.due else WorkState.NOT_DUE, reason)


def _check_repeated(
    rule: AdRule, task: RepeatedTest, aircraft: AircraftRecord, day: date, facts: Facts
) -> _Work:
    """Check a repeated test for every part it concerns."""
    parts = [p for p in aircraft.parts_on(day) if task.position in p.value.position]
    facts |= {part.value.position: part for part in parts}
    concerned = [p.value for p in parts if p.value.part_number == task.part_number]
    unnumbered = [p.value.position for p in parts if p.value.part_number is None]
    if not concerned and not unnumbered and len(parts) >= task.places:
        reason = f"no installed part has part number {task.part_number}"
        return _Work(state=WorkState.NOT_NEEDED, reasons=(reason,))
    if aircraft.ad_work is None:
        return _Work(state=WorkState.UNKNOWN, reasons=("the AD records are not available",))

    results: list[tuple[WorkState, str]] = [
        (WorkState.UNKNOWN, f"the part number is missing: {position}") for position in unnumbered
    ]
    if len(parts) < task.places:
        reason = f"only {len(parts)} of {task.places} are recorded: {task.position}"
        results.append((WorkState.UNKNOWN, reason))

    tests = _records_of(aircraft, {rule.ad_number}, day, facts)
    facts["flight hours"] = aircraft.flight_hours
    hours = aircraft.flight_hours.value
    built = aircraft.original_certificate_date.value

    limits: list[int | None] = []
    for part in concerned:
        own_tests = [t for t in tests if t.done_on >= part.installed_on]
        if own_tests:
            last = max(own_tests, key=lambda test: test.done_on)
            if last.flight_hours is None:
                limit, why = None, f"{part.position}: the test record has no flight hours"
            else:
                limit = max(last.flight_hours + task.interval_hours, task.first_by_hours)
                why = f"{part.position}: last test at {last.flight_hours} flight hours"
        elif built is not None and part.installed_on <= built:
            limit = task.first_by_hours
            why = f"{part.position}: no test since the aircraft was new"
        else:
            limit = None
            why = f"{part.position}: installed on {part.installed_on}, no test recorded since"
        limits.append(limit)

        if limit is None:
            results.append((WorkState.UNKNOWN, why))
        elif hours is None:
            results.append((WorkState.UNKNOWN, f"{why}, but the present hours are missing"))
        elif hours > limit and day > task.not_before:
            results.append((WorkState.OVERDUE, f"{why}, limit {limit}, now {hours}"))
        else:
            results.append((WorkState.NOT_DUE, f"{why}, limit {limit}, now {hours}"))

    worst = next(
        state
        for state in (WorkState.OVERDUE, WorkState.UNKNOWN, WorkState.NOT_DUE)
        if any(found is state for found, _ in results)
    )
    known = [limit for limit in limits if limit is not None]
    # Give no limit for "unknown" when a part could have an earlier one.
    complete = len(known) == task.places
    due = min(known) if known and (complete or worst is WorkState.OVERDUE) else None
    # Next to an overdue part, also name the parts that could not be checked.
    reasons = tuple(
        why
        for state, why in sorted(results, key=lambda r: r[0] is not worst)
        if state is worst or state is WorkState.UNKNOWN
    )
    return _Work(state=worst, reasons=reasons, due_hours=due)


def decide(aircraft: AircraftRecord, rule: AdRule, day: date) -> Decision:
    """Answer both questions for one aircraft and one AD."""
    finding = rule.applies_to.check(aircraft, day)
    facts: Facts = dict(finding.facts)
    if finding.applies is Applies.NO:
        work = _Work(state=WorkState.NOT_NEEDED, reasons=("the AD does not apply",))
    elif finding.applies is Applies.UNKNOWN:
        work = _Work(state=WorkState.UNKNOWN, reasons=("it is unknown whether the AD applies",))
    elif isinstance(rule.task, OneTimeTask):
        work = _check_once(rule, rule.task, aircraft, day, facts)
    else:
        work = _check_repeated(rule, rule.task, aircraft, day, facts)

    return Decision(
        aircraft_id=aircraft.aircraft_id,
        ad_number=rule.ad_number,
        document_number=rule.document_number,
        url=rule.url,
        as_of=day,
        applies=finding.applies,
        why_applies=finding.reasons,
        work=work.state,
        why_work=work.reasons,
        due_date=work.due_date,
        due_hours=work.due_hours,
        quotes=tuple(rule.quotes()),
        facts=facts,
        provenance=weakest_provenance(facts.values()),
        assumptions=rule.assumptions,
        limits=rule.limits,
    )


def decide_fleet(
    fleet: Iterable[AircraftRecord], rules: Iterable[AdRule], day: date
) -> tuple[Decision, ...]:
    """Answer both questions for every aircraft and every AD."""
    rules = tuple(rules)
    return tuple(decide(aircraft, rule, day) for aircraft in fleet for rule in rules)
