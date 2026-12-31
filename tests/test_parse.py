"""Tests for splitting ADs into paragraphs, using small made-up documents.

WHAT: Checks normal ADs, faults found in real documents, and refusals.
WHY:  Text placed under the wrong letter gives a wrong citation.
HOW:  Build a short AD, change one thing, and check the result.
DOCS: https://docs.pytest.org/en/stable/how-to/parametrize.html
"""

import pytest

from aerolex.ads.parse import ParsedAd, UnparsedAdError, parse_ad

TITLE = "<FP>2026-01-02 Demo Aircraft: Amendment 39-1; Docket No. DEMO.</FP>"
BASIC = (
    "<HD>(a) Effective Date</HD><P>Effective January 2, 2026.</P>"
    "<HD>(b) Affected ADs</HD><P>None.</P>"
    "<HD>(c) Applicability</HD><P>All Model DEMO-1 airplanes.</P>"
)


def parse(body: str, title: str = TITLE) -> ParsedAd:
    """Parse a small rule with text before the AD, a signature, and text after it."""
    ending = "<SIG><P>Signed</P></SIG><P>Not part of the AD.</P>"
    text = f"<RULE><P>Preamble.</P>{title}<EXTRACT>{body}</EXTRACT>{ending}</RULE>"
    return parse_ad("2026-1", text.encode())


def letters(ad: ParsedAd) -> list[str]:
    """Return only the paragraph letters."""
    return [paragraph.letter for paragraph in ad.paragraphs]


def test_ad_is_split_into_paragraphs() -> None:
    ad = parse(BASIC)

    assert ad.ad_number == "2026-01-02"
    assert letters(ad) == ["a", "b", "c"]
    assert ad.paragraphs[2].heading == "Applicability"
    assert ad.paragraphs[2].blocks == ("All Model DEMO-1 airplanes.",)
    assert not ad.irregular_letters


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("<FP>2026\u201301\u201302 Demo: Amendment 39-1</FP>", "2026-01-02"),
        ("<FP>AD 2026-01-02R1 Demo: Amendment 39-1</FP>", "2026-01-02R1"),
        ("<FP>92-02-14 R1 Demo: Amendment 39-1</FP>", "92-02-14R1"),
        ("<HD>2026-01-02 Demo</HD><P>Amendment 39-1; Docket No. DEMO.</P>", "2026-01-02"),
    ],
)
def test_ad_number_variants(title: str, expected: str) -> None:
    assert parse(BASIC, title).ad_number == expected


def test_list_items_stay_inside_their_paragraph() -> None:
    body = (
        BASIC + "<HD>(d) Actions</HD><P>(1) Inspect.</P><P>(i) The left side.</P><P>(ii) Right</P>"
    )

    ad = parse(body)

    assert letters(ad) == ["a", "b", "c", "d"]
    assert ad.paragraphs[3].blocks == ("(1) Inspect.", "(i) The left side.", "(ii) Right")


def test_heading_with_the_wrong_tag_is_recognised() -> None:
    ad = parse(BASIC + "<P>(d) Subject</P><P>Code 27.</P><HD>(e) Reason</HD><P>Cracks.</P>")

    assert letters(ad) == ["a", "b", "c", "d", "e"]
    assert ad.paragraphs[3].blocks == ("Code 27.",)
    assert not ad.irregular_letters


@pytest.mark.parametrize("letter", ["c", "e"])
def test_repeated_or_skipped_letter_is_flagged(letter: str) -> None:
    ad = parse(BASIC + f"<HD>({letter}) Compliance</HD><P>Within 30 days.</P>")

    assert letters(ad) == ["a", "b", "c", letter]
    assert ad.irregular_letters


def test_tables_lists_and_figures_are_not_lost() -> None:
    table = (
        "<GPOTABLE><TTITLE>Table 1</TTITLE><BOXHD><CHED>Group</CHED><CHED>Time</CHED></BOXHD>"
        "<ROW><ENT>1</ENT><ENT>30 days</ENT></ROW></GPOTABLE>"
    )
    others = "<LI>Do the inspection.</LI><GPH><GID>ER01</GID></GPH>"

    ad = parse(BASIC + "<HD>(d) Compliance</HD>" + table + others)

    assert ad.paragraphs[3].blocks == (
        "Table 1",
        "Group | Time",
        "1 | 30 days",
        "Do the inspection.",
        "[Figure not included: ER01]",
    )


def test_figure_warning_names_every_paragraph_with_figures() -> None:
    figure = "<GPH><GID>ER01</GID></GPH>"
    formula = "<MATH><MID>ER02</MID></MATH>"
    body = BASIC + f"<HD>(d) Compliance</HD><P>See figure 1.</P>{figure}{formula}"

    ad = parse(body + f"<HD>(e) Actions</HD>{figure}")

    assert [paragraph.figure_count for paragraph in ad.paragraphs] == [0, 0, 0, 2, 1]
    warning = ad.figure_warning()
    assert warning is not None
    assert "AD 2026-01-02" in warning
    assert "(d): 2, (e): 1." in warning


def test_ad_without_figures_has_no_warning() -> None:
    assert parse(BASIC + "<HD>(d) Actions</HD><P>See Figure 1.</P>").figure_warning() is None


@pytest.mark.parametrize(
    ("body", "title", "reason"),
    [
        ("<P>Older format without letters.</P>", TITLE, "no paragraph"),
        (BASIC, "<FP>2026-01 Demo: Amendment 39-1</FP>", "no AD number"),
        (BASIC.replace("Applicability", "Scope"), TITLE, "no applicability"),
    ],
)
def test_document_without_the_basics_is_refused(body: str, title: str, reason: str) -> None:
    with pytest.raises(UnparsedAdError, match=reason):
        parse(body, title)
