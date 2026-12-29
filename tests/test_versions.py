"""Tests for finding replaced, removed and affected ADs.

WHAT: Checks how wording becomes links, and how links become states.
WHY:  A wrong link either hides a valid AD or presents an old one as current.
HOW:  Build small ADs that differ only in their "Affected ADs" paragraph.
DOCS: https://docs.pytest.org/en/stable/how-to/parametrize.html
"""

import pytest

from aerolex.ads.build import AdRecord
from aerolex.ads.parse import AdParagraph, ParsedAd
from aerolex.ads.versions import State, find_links, find_states

A, B, C, D = "2023-01-01", "2024-01-01", "2025-01-01", "2026-01-01"


def make_record(ad_number: str, affected: str = "None.", action: str = "Final rule.") -> AdRecord:
    """Return a record whose "Affected ADs" paragraph has this text."""
    paragraphs = (
        AdParagraph(letter="b", heading="Affected ADs", blocks=(affected,)),
        AdParagraph(letter="c", heading="Applicability", blocks=("Model DEMO-1 airplanes.",)),
        AdParagraph(letter="g", heading="Actions", blocks=("As AD 1999-09-09 requires.",)),
    )
    ad = ParsedAd(
        document_number=f"doc-{ad_number}",
        ad_number=ad_number,
        title_line=f"{ad_number} Demo",
        paragraphs=paragraphs,
        irregular_letters=False,
    )
    return AdRecord(
        document_number=ad.document_number, header="", action=action, ad=ad, problems=()
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("None.", {}),
        (f"This AD replaces AD {A}, Amendment 39-22427 (88 FR 33817) (AD {A}).", {A: "replaces"}),
        ("This AD replaces AD 2023\u201301\u201301.", {A: "replaces"}),
        ("This emergency AD supersedes AD 2023-01-01 R1.", {"2023-01-01R1": "replaces"}),
        (f"This AD replaces AD {A}; and AD {B}.", {A: "replaces", B: "replaces"}),
        (f"This AD replaces AD {A}. This AD also affects AD {B}.", {A: "replaces", B: "affects"}),
        (f"This AD replaces AD {A}. It affects parts kept from AD {A}.", {A: "replaces"}),
        (f"This action removes AD {A}.", {A: "removes"}),
        (f"Certain requirements terminate those of AD {A}.", {A: "affects"}),
        (f"See AD {A}.", {A: "affects"}),
    ],
)
def test_wording_becomes_links(text: str, expected: dict[str, str]) -> None:
    links = find_links(make_record(D, text))

    assert {link.earlier_ad: link.kind for link in links} == expected
    assert all(link.quote == text for link in links)


def test_removal_document_removes_even_if_the_text_says_replaces() -> None:
    record = make_record(D, f"This AD replaces AD {A}.", action="Final rule; removal.")

    assert find_links(record)[0].kind == "removes"


def test_chain_is_followed_to_the_end() -> None:
    states = find_states(
        [
            make_record(A),
            make_record(B, f"This AD replaces AD {A}."),
            make_record(C, f"This AD replaces AD {B}."),
        ]
    )

    assert states[A].state is State.REPLACED
    assert states[A].current_ads == (C,)
    assert states[A].links[0].later_ad == B
    assert states[C].state is State.LATEST
    assert states[C].current_ads == (C,)


def test_two_replacements_are_both_shown() -> None:
    states = find_states(
        [
            make_record(A),
            make_record(B, f"This AD replaces AD {A}."),
            make_record(C, f"This AD replaces AD {A}."),
        ]
    )

    assert states[A].current_ads == (B, C)


def test_affected_ad_stays_current() -> None:
    states = find_states([make_record(A), make_record(B, f"This AD affects AD {A}.")])

    assert states[A].state is State.AFFECTED
    assert states[A].current_ads == (A,)


def test_removed_ad_has_no_current_ad() -> None:
    states = find_states([make_record(A), make_record(B, f"This AD removes AD {A}.")])

    assert states[A].state is State.REMOVED
    assert states[A].current_ads == ()


def test_ads_that_point_to_each_other_do_not_loop_forever() -> None:
    states = find_states(
        [make_record(A, f"This AD replaces AD {B}."), make_record(B, f"This AD replaces AD {A}.")]
    )

    assert states[A].state is State.REPLACED


def test_ad_that_was_not_parsed_gives_no_links() -> None:
    record = AdRecord(document_number="2026-9", header="", action="", ad=None, problems=("x",))

    assert find_links(record) == []
    assert find_states([record]) == {}
