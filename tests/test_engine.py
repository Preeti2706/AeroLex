"""Tests for the rules engine. They need no downloaded data."""

from datetime import date, timedelta
from itertools import product

import pytest

from aerolex.ads.build import AdRecord
from aerolex.ads.parse import AdParagraph, ParsedAd
from aerolex.ads.versions import AdState, State
from aerolex.engine.ad_rules import RULES, AdRule, RuleError, check_rules
from aerolex.engine.conditions import AllOf, AnyOf, ModelIs, Quote
from aerolex.engine.decide import Decision, decide, decide_fleet
from aerolex.engine.outcomes import Applies, WorkState
from aerolex.fleet.records import AircraftRecord
from aerolex.fleet.synthetic import ANSWERS_PATH, AS_OF, answers_csv, make_fleet
from aerolex.provenance import Provenance

YES, NO, UNKNOWN = Applies.YES, Applies.NO, Applies.UNKNOWN
RULE = {rule.ad_number: rule for rule in RULES}
RUDDER, SWITCH = RULE["2024-03-04"], RULE["2022-24-09"]
FLEET, ANSWERS = make_fleet()


def aircraft_of(case: str) -> AircraftRecord:
    aircraft_id = next(a.aircraft_id for a in ANSWERS if a.case == case)
    return next(a for a in FLEET if a.aircraft_id == aircraft_id)


def with_value(aircraft: AircraftRecord, **values: object) -> AircraftRecord:
    """Return the aircraft with some single facts changed."""
    data = aircraft.model_dump()
    for name, value in values.items():
        data[name]["value"] = value
    return AircraftRecord.model_validate(data)


# --- Against the answer key ---


@pytest.mark.parametrize("seed", range(25))
def test_every_answer_is_right_for_any_seed(seed: int) -> None:
    fleet, answers = make_fleet(seed)
    decisions = {(d.aircraft_id, d.ad_number): d for d in decide_fleet(fleet, RULES, AS_OF)}
    assert len(decisions) == len(answers) == 192
    for a in answers:
        d = decisions[a.aircraft_id, a.ad_number]
        assert (d.applies, d.work, d.due_date, d.due_hours) == (
            a.applies,
            a.work,
            a.due_date,
            a.due_hours,
        ), f"{a.aircraft_id} {a.ad_number} {a.case}"


# --- Missing data ---


def _without_one_fact(aircraft: AircraftRecord) -> list[AircraftRecord]:
    """Return copies of the aircraft in which one fact is missing."""
    names = (
        "model",
        "line_number",
        "engine_model",
        "original_certificate_date",
        "flight_hours",
    )
    copies = [with_value(aircraft, **{name: None}) for name in names]
    copies.append(
        with_value(aircraft, original_certificate_date=None, latest_certificate_date=None)
    )
    data = aircraft.model_dump()
    copies.append(AircraftRecord.model_validate(data | {"ad_work": None}))
    for index in range(len(data["parts"])):
        parts = data["parts"]
        copies.append(
            AircraftRecord.model_validate(data | {"parts": parts[:index] + parts[index + 1 :]})
        )
        blank = parts[index] | {"value": parts[index]["value"] | {"part_number": None}}
        changed = [*parts[:index], blank, *parts[index + 1 :]]
        copies.append(AircraftRecord.model_validate(data | {"parts": changed}))
    return copies


def test_a_missing_fact_never_turns_into_a_wrong_answer() -> None:
    checked = 0
    for aircraft, rule in product(FLEET, RULES):
        before = decide(aircraft, rule, AS_OF)
        for poorer in _without_one_fact(aircraft):
            after = decide(poorer, rule, AS_OF)
            assert after.applies in (before.applies, UNKNOWN)
            if after.work is WorkState.DONE:
                assert before.work is WorkState.DONE
            if before.applies is YES and after.work is WorkState.NOT_NEEDED:
                assert before.work is WorkState.NOT_NEEDED
            checked += 1
    assert checked > 2000


# --- Three-way logic ---


@pytest.mark.parametrize(
    ("known", "all_of", "any_of"),
    [
        ((YES, YES), YES, YES),
        ((YES, NO), NO, YES),
        ((YES, UNKNOWN), UNKNOWN, YES),
        ((NO, UNKNOWN), NO, UNKNOWN),
        ((NO, NO), NO, NO),
        ((UNKNOWN, UNKNOWN), UNKNOWN, UNKNOWN),
    ],
)
def test_all_of_and_any_of(
    known: tuple[Applies, Applies], all_of: Applies, any_of: Applies
) -> None:
    # Two independent facts: the model and the engine.
    model, engine = known
    aircraft = with_value(
        FLEET[0],
        model={YES: "737-8", NO: "737-800", UNKNOWN: None}[model],
        engine_model={YES: "LEAP-1B28", NO: "CFM56-7B26", UNKNOWN: None}[engine],
    )
    checks = (
        ModelIs(models=("737-8",), quote=Quote(paragraph="c", text="x")),
        RULE["2023-07-11"].applies_to.conditions[0],
    )
    assert AllOf(conditions=checks).check(aircraft, AS_OF).applies is all_of
    assert AnyOf(conditions=checks).check(aircraft, AS_OF).applies is any_of


@pytest.mark.parametrize(
    ("original", "latest", "expected"),
    [
        (date(2023, 12, 20), None, YES),
        (date(2023, 12, 21), None, NO),
        (None, date(2023, 12, 20), YES),
        (None, date(2023, 12, 21), UNKNOWN),
        (None, None, UNKNOWN),
    ],
)
def test_certificate_dates(original: date | None, latest: date | None, expected: Applies) -> None:
    aircraft = with_value(
        FLEET[0], original_certificate_date=original, latest_certificate_date=latest
    )
    assert decide(aircraft, RUDDER, AS_OF).applies is expected


# --- Work and due dates ---


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2024, 3, 13), WorkState.NOT_DUE),
        (date(2024, 3, 14), WorkState.OVERDUE),
    ],
)
def test_one_time_work_is_late_only_after_the_last_day(day: date, expected: WorkState) -> None:
    decision = decide(aircraft_of("overdue AD"), RUDDER, day)
    assert decision.work is expected
    assert decision.due_date == date(2024, 3, 13)


def test_work_recorded_later_does_not_count_yet() -> None:
    aircraft = aircraft_of("certificate on the last day")
    done_on = next(
        w.value.done_on for w in aircraft.ad_work or () if w.value.ad_number == "2024-03-04"
    )
    assert decide(aircraft, RUDDER, done_on).work is WorkState.DONE
    assert decide(aircraft, RUDDER, done_on - timedelta(days=1)).work is not WorkState.DONE


def test_one_missing_paragraph_means_not_done() -> None:
    aircraft = FLEET[0].model_dump()
    for work in aircraft["ad_work"]:
        if work["value"]["ad_number"] == "2026-14-11":
            work["value"]["paragraphs"] = ("g",)
    decision = decide(AircraftRecord.model_validate(aircraft), RULE["2026-14-11"], AS_OF)
    assert decision.work is WorkState.OVERDUE
    assert "(h)" in decision.why_work[0]


def test_switches_are_not_late_in_the_first_90_days() -> None:
    aircraft = aircraft_of("switch part number missing")
    data = aircraft.model_dump() | {"ad_work": ()}
    switches = [p for p in data["parts"] if "switch" in p["value"]["position"]]
    for part in switches:
        part["value"]["part_number"] = "214C50-2"
        part["value"]["installed_on"] = date(2020, 1, 1)
    aged = with_value(
        AircraftRecord.model_validate(data), original_certificate_date=date(2020, 1, 1)
    )
    assert decide(aged, SWITCH, date(2023, 4, 26)).work is WorkState.NOT_DUE
    assert decide(aged, SWITCH, date(2023, 4, 27)).work is WorkState.OVERDUE


def test_overdue_part_also_names_the_part_that_could_not_be_checked() -> None:
    decision = decide(aircraft_of("switch part number missing"), SWITCH, AS_OF)
    assert decision.work is WorkState.OVERDUE
    assert "switch 2" in decision.why_work[0]
    assert "part number is missing" in decision.why_work[1]


# --- What a decision must carry ---


def test_decision_can_be_checked_and_saved() -> None:
    for decision in decide_fleet(FLEET, RULES, AS_OF):
        assert decision.why_applies and decision.why_work and decision.quotes
        assert decision.facts
        assert decision.provenance is Provenance.SYNTHETIC
        assert decision.url.endswith(decision.document_number)
        assert Decision.model_validate_json(decision.model_dump_json()).work is decision.work


def test_only_records_about_this_ad_are_used() -> None:
    decision = decide(FLEET[0], SWITCH, AS_OF)
    records = [name for name in decision.facts if name.startswith("record of AD")]
    assert records and all("2022-24-09" in name for name in records)


# --- Rules against the AD text ---


def _record_for(rule: AdRule, skip: str = "") -> AdRecord:
    """Return an AD that says exactly what the rule quotes, except `skip`."""
    paragraphs = tuple(
        AdParagraph(letter=q.paragraph, heading="", blocks=(q.text,))
        for q in rule.quotes()
        if q.text != skip
    )
    parsed = ParsedAd(
        document_number=rule.document_number,
        ad_number=rule.ad_number,
        title_line="",
        paragraphs=paragraphs,
        irregular_letters=False,
    )
    return AdRecord(
        document_number=rule.document_number, header="", action="", ad=parsed, problems=()
    )


def _state(number: str, state: State, current: str) -> AdState:
    return AdState(ad_number=number, state=state, current_ads=(current,), links=())


LATEST = _state("2024-03-04", State.LATEST, "2024-03-04")


def test_rule_that_matches_its_ad_is_accepted() -> None:
    check_rules([RUDDER], [_record_for(RUDDER)], [LATEST])


def test_wrong_quote_is_refused() -> None:
    record = _record_for(RUDDER, skip="issued on or before December 20, 2023")
    with pytest.raises(RuleError, match="does not say"):
        check_rules([RUDDER], [record], [LATEST])


def test_replaced_or_missing_ad_is_refused() -> None:
    replaced = _state("2024-03-04", State.REPLACED, "2026-01-01")
    with pytest.raises(RuleError, match="replaced"):
        check_rules([RUDDER], [_record_for(RUDDER)], [replaced])
    with pytest.raises(RuleError, match="not found"):
        check_rules([RUDDER], [], [LATEST])


def test_forgotten_earlier_ad_is_refused() -> None:
    earlier = _state("2020-01-01", State.REPLACED, "2024-03-04")
    with pytest.raises(RuleError, match="also replaces 2020-01-01"):
        check_rules([RUDDER], [_record_for(RUDDER)], [LATEST, earlier])


def test_committed_key_is_the_one_tested_here() -> None:
    assert ANSWERS_PATH.read_text(encoding="utf-8") == answers_csv(ANSWERS)
