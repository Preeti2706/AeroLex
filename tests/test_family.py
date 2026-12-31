"""Tests for deciding which ADs concern the 737-8 family.

WHAT: Checks each rule with short sentences modelled on real AD wording.
WHY:  A wrong "no" hides an AD from every later step, so nobody would see it.
HOW:  Put one applicability sentence in a small AD and check the answer.
DOCS: https://docs.pytest.org/en/stable/how-to/parametrize.html
"""

from datetime import date

import pytest

from aerolex.ads.family import Answer, FamilyDecision, decide_family
from aerolex.ads.parse import AdParagraph, ParsedAd


def decide(applicability: str, other_text: str = "None.") -> FamilyDecision:
    """Return the decision for an AD with this applicability paragraph."""
    return decide_family(
        ParsedAd(
            document_number="2026-1",
            ad_number="2026-01-02",
            title_line="2026-01-02 Demo",
            paragraphs=(
                AdParagraph(letter="b", heading="Affected ADs", blocks=(other_text,)),
                AdParagraph(letter="c", heading="Applicability", blocks=(applicability,)),
            ),
            irregular_letters=False,
        ),
        published=date(2011, 12, 30),
    )


@pytest.mark.parametrize(
    "text",
    [
        "This AD applies to The Boeing Company Model 737-8, 737-8200, and 737-9 airplanes.",
        "This AD applies to all The Boeing Company Model 737\u20138 and \u20139 airplanes.",
        "This AD applies to Model 737-700,-800, and -8 airplanes.",
        "This AD applies to all The Boeing Company Model 737 airplanes.",
        "This AD applies to all Model 737 series airplanes, excluding Model 737-100 and -200.",
        "This AD applies to all Model 737 airplanes powered by LEAP-1B engines.",
        "This AD applies to CFM International, S.A. Model LEAP-1B21 and LEAP-1B28 engines.",
    ],
)
def test_family_is_recognised_in_different_wordings(text: str) -> None:
    assert decide(text).answer is Answer.YES


@pytest.mark.parametrize(
    "text",
    [
        "This AD applies to The Boeing Company Model 737-800 and -900ER series airplanes.",
        "This AD applies to The Boeing Company Model 737-9 airplanes.",
        "This AD applies to The Boeing Company Model 747-8 and 787-8 airplanes.",
        "This AD applies to the airplanes identified below. (1) Airbus Model A330 airplanes.",
        "This AD applies to all helicopters equipped with a radio altimeter.",
        "This AD applies to Model 737-800 airplanes, except those with LEAP-1B engines.",
    ],
)
def test_other_products_are_not_the_family(text: str) -> None:
    assert decide(text).answer is Answer.NO


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("This AD applies to all transport and commuter category airplanes.", "in general"),
        ("This AD applies to the airplanes identified in EASA AD 2021-0234.", "in general"),
        ("This AD applies to Demo seats installed on Airbus Model A320 airplanes.", "equipment"),
        ("This AD applies to Demo oxygen masks.", "equipment"),
        ("This AD applies to Model 737 airplanes, except Model 737-8 airplanes.", "exception"),
    ],
)
def test_unclear_cases_go_to_a_person(text: str, reason: str) -> None:
    decision = decide(text)

    assert decision.answer is Answer.REVIEW
    assert reason in decision.reason


@pytest.mark.parametrize(
    ("published", "expected"),
    [
        (date(2011, 12, 31), Answer.NOT_COVERED),
        (date(2012, 1, 1), Answer.REVIEW),
    ],
)
def test_ad_that_was_not_parsed_is_never_a_no(published: date, expected: Answer) -> None:
    assert decide_family(None, published).answer is expected


def test_only_the_applicability_paragraph_decides() -> None:
    decision = decide("This AD applies to Airbus Model A320 airplanes.", "Model 737-8 airplanes.")

    assert decision.answer is Answer.NO


def test_quote_shows_the_words_behind_the_answer() -> None:
    assert decide("This AD applies to Model 737-8 and -9 airplanes.").quote == "737-8 and -9"
