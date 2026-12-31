"""Tests for the golden questions and their checker. They need no downloaded data."""

from collections import Counter
from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from aerolex.ads.versions import AdState, State
from aerolex.evaluation.golden import (
    Behaviour,
    GoldenQuestion,
    Split,
    check_questions,
    covers,
    due_date,
    load_answer_key,
    load_questions,
)
from aerolex.search.passages import Passage, SourceKind

KEY = {("DEMO-001", "2024-01-01"): ("applicable", "done")}
FLOWN = {"DEMO-001": 1500}


def passage(source: str = "2024-01-01", paragraph: str = "(g)") -> Passage:
    return Passage(
        passage_id=f"{source} {paragraph}",
        kind=SourceKind.AD,
        source=source,
        title="Title",
        paragraph=paragraph,
        heading="Inspection",
        text="Within 30 days, inspect the 737\u20138\nfor missing bolts.",
        about="",
        url="https://example.com",
        as_of=date(2024, 1, 1).isoformat(),
        effective=date(2024, 1, 31),
    )


def question(**changes: Any) -> GoldenQuestion:
    values: dict[str, Any] = {
        "id": "G01",
        "split": "dev",
        "type": "direct",
        "question": "What must be inspected?",
        "behaviour": "answer",
        "claims": [{"text": "Bolts.", "kind": "source", "proof": ["2024-01-01 (g)"]}],
        "must_show": ["affected aircraft"],
        "evidence": [
            {
                "source": "2024-01-01",
                "paragraph": "(g)",
                "quote": "inspect the 737-8 for missing bolts",
            }
        ],
        "must_not": [],
        "fleet": [],
        "due_dates": [],
        "hours": [],
    }
    return GoldenQuestion.model_validate(values | changes)


def state(number: str, *current: str) -> AdState:
    return AdState.model_construct(
        ad_number=number,
        state=State.REPLACED if current else State.LATEST,
        current_ads=current or (number,),
    )


def check(*questions: GoldenQuestion, states: tuple[AdState, ...] = ()) -> list[str]:
    return check_questions(questions, [passage()], {s.ad_number: s for s in states}, KEY, FLOWN)


def test_a_correct_question_passes_despite_other_dashes_and_line_breaks() -> None:
    assert check(question()) == []


@pytest.mark.parametrize(
    "change",
    [
        {"source": "2024-01-02"},
        {"paragraph": "(h)"},
        {"quote": "inspect the 737-9 for missing bolts"},
    ],
)
def test_a_quote_that_is_not_there_is_reported(change: dict[str, str]) -> None:
    proof = question().evidence[0].model_dump() | change
    label = f"{proof['source']} {proof['paragraph']}"
    claim = {"text": "Bolts.", "kind": "source", "proof": [label]}
    problems = check(question(evidence=[proof], claims=[claim]))
    assert len(problems) == 1
    assert "does not say" in problems[0]


def test_an_answer_needs_evidence_but_a_follow_up_question_does_not() -> None:
    claims = [{"text": "Say what is missing.", "kind": "aerolex", "proof": []}]
    assert check(question(evidence=[], claims=claims)) == ["G01: an answer needs evidence"]
    assert check(question(evidence=[], claims=claims, behaviour="ask", must_show=[])) == []


@pytest.mark.parametrize(
    ("claims", "problem"),
    [
        ([("source", ["2024-01-01 (g)"]), ("source", [])], "no proof for: Bolts."),
        ([("source", ["2024-01-01 (g)"]), ("calculated", [])], "no proof for: Bolts."),
        ([("source", ["2024-01-01 (g)", "39.7"])], "uses 39.7, which is not in the evidence"),
        ([("aerolex", [])], "no claim uses 2024-01-01 (g)"),
    ],
)
def test_claims_and_evidence_belong_together(
    claims: list[tuple[str, list[str]]], problem: str
) -> None:
    made = [{"text": "Bolts.", "kind": kind, "proof": proof} for kind, proof in claims]
    problems = check(question(claims=made))
    assert len(problems) == 1
    assert problem in problems[0]


def test_an_answer_must_say_which_aircraft_it_is_about() -> None:
    assert check(question(must_show=["table"])) == [
        "G01: an answer must say which aircraft it is about"
    ]


@pytest.mark.parametrize(
    ("count", "unit", "expected"),
    [
        (30, "days", date(2024, 3, 1)),  # a leap year
        (1, "months", date(2024, 2, 29)),
        (11, "months", date(2024, 12, 31)),
        (24, "months", date(2026, 1, 31)),
        (8, "years", date(2032, 1, 31)),
    ],
)
def test_due_date(count: int, unit: str, expected: date) -> None:
    assert due_date(date(2024, 1, 31), count, unit) == expected
    assert due_date(date(2018, 11, 15), 8, "years") == date(2026, 11, 15)


def said(text: str) -> list[dict[str, Any]]:
    return [{"text": text, "kind": "calculated", "proof": ["2024-01-01 (g)"]}]


def test_due_dates_are_calculated_again_and_must_be_said() -> None:
    limit = {"ad": "2024-01-01", "count": 30, "unit": "days", "due": "2024-03-01"}
    claims = said("Due by March 1, 2024.")
    assert check(question(due_dates=[limit], claims=claims)) == []
    assert check(question(due_dates=[limit])) == ["G01: no claim says 2024-03-01"]
    wrong = check(question(due_dates=[limit | {"count": 31}], claims=claims))
    assert wrong == ["G01: 2024-01-01: the due date is 2024-03-02, not 2024-03-01"]
    unknown = check(question(due_dates=[limit | {"ad": "2024-09-09"}], claims=claims))
    assert "the due date is None" in unknown[0]


def test_hours_are_calculated_again_and_must_be_said() -> None:
    hours = {"aircraft": "DEMO-001", "limit": 3000, "flown": 1500, "left": 1500}
    claims = said("1,500 hours are left.")
    assert check(question(hours=[hours], claims=claims)) == []
    assert check(question(hours=[hours])) == ["G01: no claim says 1,500 hours"]
    late = hours | {"limit": 0, "left": -1500}
    assert check(question(hours=[late], claims=claims)) == []
    assert "is not 1500" in check(question(hours=[hours | {"limit": 2000}], claims=claims))[0]
    flown = check(question(hours=[hours | {"flown": 1400, "left": 1600}], claims=claims))
    assert flown[0] == "G01: DEMO-001 has flown 1500, not 1400"


def test_evidence_from_a_replaced_ad_is_reported() -> None:
    problems = check(question(), states=(state("2024-01-01", "2025-01-01"),))
    assert problems == ["G01: 2024-01-01 has been replaced"]


def test_a_question_about_a_replaced_ad_must_show_the_new_one() -> None:
    asked = question(question="What does AD 2020-01-01 say?")
    assert check(asked, states=(state("2020-01-01", "2024-01-01"),)) == []
    problems = check(asked, states=(state("2020-01-01", "2024-09-09"),))
    assert problems == ["G01: does not show the AD that replaced 2020-01-01"]


def test_a_fleet_result_must_match_the_answer_key() -> None:
    good = {"aircraft": "DEMO-001", "ad": "2024-01-01", "applies": "applicable", "work": "done"}
    assert check(question(fleet=[good])) == []
    assert "answer key says" in check(question(fleet=[good | {"work": "overdue"}]))[0]
    assert "None" in check(question(fleet=[good | {"aircraft": "DEMO-099"}]))[0]


def test_the_same_id_twice_is_reported() -> None:
    assert check(question(), question()) == ["G01: this ID is used twice"]


def test_a_misspelled_field_or_value_is_refused() -> None:
    with pytest.raises(ValidationError):
        question(behaviour="guess")
    with pytest.raises(ValidationError):
        question(notes="extra")


@pytest.mark.parametrize(
    ("label", "paragraph", "expected"),
    [
        ("(g)", "(g)", True),
        ("(g)", "(h)", False),
        ("(a) to (b)(3)", "(b)(2)", True),
        ("(a) to (b)(3)", "(c)", False),
        ("(c) to (d)", "(b)", False),
        ("", "", True),
        ("(a)", "", False),
        ("", "(a)", False),
    ],
)
def test_covers(label: str, paragraph: str, expected: bool) -> None:
    assert covers(label, paragraph) is expected


def test_the_real_questions() -> None:
    questions = load_questions()
    assert len({item.id for item in questions}) == len(questions) == 40
    assert Counter(item.split for item in questions) == {Split.DEV: 24, Split.TEST: 16}
    assert {item.type for item in questions if item.split is Split.TEST} >= {
        item.type for item in questions if item.behaviour is not Behaviour.DECLINE
    }
    key = load_answer_key()
    for item in questions:
        for result in item.fleet:
            assert key[result.aircraft, result.ad] == (result.applies, result.work)
