"""Tests for the aircraft schema and the made-up demo fleet."""

from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from aerolex.fleet.records import AircraftRecord
from aerolex.fleet.synthetic import (
    ADS,
    ANSWERS_PATH,
    AS_OF,
    DUE,
    HARD_CASES,
    HOUSING_PART,
    PRESSURE_SWITCH,
    SWITCHES,
    Answer,
    Applies,
    SyntheticFleetSource,
    WorkState,
    answers_csv,
    make_fleet,
)
from aerolex.provenance import Provenance

FLEET, ANSWERS = make_fleet()
SEEDS = range(25)


def the_case(name: str) -> tuple[AircraftRecord, dict[str, Answer]]:
    """Return the aircraft with this planted difficulty, and its answers by AD."""
    answers = {a.ad_number: a for a in ANSWERS if a.case == name}
    aircraft_id = next(iter(answers.values())).aircraft_id
    return next(a for a in FLEET if a.aircraft_id == aircraft_id), answers


def changed(**changes: object) -> dict[str, object]:
    return FLEET[0].model_dump() | changes


# --- The generator ---


def test_same_seed_gives_the_same_fleet() -> None:
    assert make_fleet(3) == make_fleet(3)
    assert make_fleet(3) != make_fleet(4)


def test_every_value_is_labelled_synthetic() -> None:
    for aircraft in FLEET:
        facts = list(aircraft.facts())
        assert len(facts) >= 9
        assert {fact.provenance for fact in facts} == {Provenance.SYNTHETIC}


def test_every_aircraft_has_one_answer_per_ad() -> None:
    pairs = Counter((a.aircraft_id, a.ad_number) for a in ANSWERS)
    assert pairs == Counter((a.aircraft_id, ad) for a in FLEET for ad in ADS)
    assert len(FLEET) == 32


def test_every_planted_case_is_present_once_and_decides_something() -> None:
    deciding = {a.case for a in ANSWERS if a.decides}
    assert deciding == {name for name, _, _ in HARD_CASES}
    assert len({name for name, _, _ in HARD_CASES}) == len(HARD_CASES)
    for name in deciding:
        assert len({a.aircraft_id for a in ANSWERS if a.case == name}) == 1


def test_records_do_not_reveal_the_answers() -> None:
    text = "".join(a.model_dump_json() for a in SyntheticFleetSource().load())
    assert not any(name in text for name, _, _ in HARD_CASES if name not in ("737-800", "737-8200"))
    assert "reason" not in text


def test_committed_answer_key_matches_the_generator() -> None:
    assert Path(ANSWERS_PATH).read_text(encoding="utf-8") == answers_csv(ANSWERS)


def test_saved_aircraft_can_be_read_back() -> None:
    for aircraft in FLEET:
        assert AircraftRecord.model_validate_json(aircraft.model_dump_json()) == aircraft


# --- The records make sense, for any seed ---


@pytest.mark.parametrize("seed", SEEDS)
def test_records_are_consistent(seed: int) -> None:
    fleet, _ = make_fleet(seed)
    lines = [a.line_number.value for a in fleet if a.line_number.value is not None]
    assert len(lines) == len(set(lines))

    for aircraft in fleet:
        built = aircraft.original_certificate_date.value
        hours = aircraft.flight_hours.value
        assert all(part.value.installed_on <= AS_OF for part in aircraft.parts)
        if built and hours is not None:
            assert 6.9 <= hours / (AS_OF - built).days <= 10.1
            on_first_day = [p for p in aircraft.parts if p.value.installed_on == built]
            assert len({p.value.position for p in on_first_day}) in (2, 4)
        for work in aircraft.ad_work or ():
            assert work.value.done_on <= AS_OF
            assert built is None or work.value.done_on >= built
            if work.value.flight_hours is not None and hours is not None:
                assert 0 <= work.value.flight_hours <= hours


# --- The answer key, checked in a second way ---


@pytest.mark.parametrize("seed", SEEDS)
def test_answers_do_not_contradict_themselves_or_the_records(seed: int) -> None:
    fleet, answers = make_fleet(seed)
    aircraft = {a.aircraft_id: a for a in fleet}
    for answer in answers:
        record = aircraft[answer.aircraft_id]
        assert (answer.applies is Applies.YES) or answer.work in (
            WorkState.NOT_NEEDED,
            WorkState.UNKNOWN,
        )
        done = [w for w in record.ad_work or () if w.value.ad_number == answer.ad_number]
        if answer.work is WorkState.DONE:
            assert len(done) == 1
            assert done[0].value.done_on <= DUE[answer.ad_number]
        if answer.applies is Applies.NO:
            assert not done
        if answer.ad_number == PRESSURE_SWITCH and answer.due_hours is not None:
            tests = [w.value.flight_hours for w in done]
            assert answer.due_hours == (max(tests[0] + 2000, 2000) if tests else 2000)
            if record.flight_hours.value is not None:
                late = record.flight_hours.value > answer.due_hours
                assert answer.work is (WorkState.OVERDUE if late else WorkState.NOT_DUE)


@pytest.mark.parametrize(
    ("ad", "start", "days"),
    [
        ("2024-03-04", date(2024, 2, 12), 30),
        ("2021-09-08", date(2021, 4, 30), 0),
        ("2023-05-06", date(2023, 5, 10), 60),
        ("2026-14-11", date(2026, 7, 16), 30),
    ],
)
def test_due_dates(ad: str, start: date, days: int) -> None:
    assert DUE[ad] == start + timedelta(days=days)


@pytest.mark.parametrize(
    ("case", "ad"),
    [
        ("missing part number", "2023-07-11"),
        ("serial list not available", "2023-07-11"),
        ("certificate date missing", "2024-03-04"),
        ("certificate date missing", "2021-09-08"),
        ("only a later certificate known", "2024-03-04"),
        ("line number missing", "2021-09-08"),
    ],
)
def test_a_missing_fact_gives_unknown(case: str, ad: str) -> None:
    assert the_case(case)[1][ad].applies is Applies.UNKNOWN


def test_missing_ad_records_never_count_as_done() -> None:
    aircraft, answers = the_case("AD records not available")
    assert aircraft.ad_work is None
    applicable = [a for a in answers.values() if a.applies is Applies.YES]
    assert len(applicable) == 5
    assert {a.work for a in applicable} == {WorkState.UNKNOWN}


def test_work_under_a_replaced_ad_is_not_accepted() -> None:
    aircraft, answers = the_case("work done under a replaced AD")
    numbers = {w.value.ad_number for w in aircraft.ad_work or ()}
    assert "2026-13-05" in numbers and "2026-14-11" not in numbers
    assert answers["2026-14-11"].work is WorkState.OVERDUE


# --- The schema ---


def test_parts_on_a_day_follow_a_swap() -> None:
    aircraft, _ = the_case("swapped part")
    swap = date(2024, 9, 14)

    def has_named_part(day: date) -> bool:
        return any(p.value.part_number == HOUSING_PART for p in aircraft.parts_on(day))

    assert has_named_part(swap - timedelta(days=1))
    assert not has_named_part(swap)
    assert len(aircraft.parts_on(swap)) == 4


def test_synthetic_data_cannot_carry_a_real_tail_number() -> None:
    with pytest.raises(ValidationError, match="no DEMO-000 style ID"):
        AircraftRecord.model_validate(changed(aircraft_id="N12345"))


def test_two_parts_cannot_be_in_one_place() -> None:
    parts = FLEET[0].model_dump()["parts"]
    twice = [p for p in parts if p["value"]["position"] == SWITCHES[0]] * 2
    with pytest.raises(ValidationError, match="two parts at once"):
        AircraftRecord.model_validate(changed(parts=twice))


def test_part_cannot_be_removed_before_it_was_installed() -> None:
    part = FLEET[0].model_dump()["parts"][0]
    part["value"]["removed_on"] = date(2000, 1, 1)
    with pytest.raises(ValidationError, match="removed before"):
        AircraftRecord.model_validate(changed(parts=[part]))
