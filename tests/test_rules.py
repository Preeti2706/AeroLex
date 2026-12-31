"""Tests for downloading and parsing regulation text.

WHAT: Checks paragraph numbers, lost text, pending changes and the download check.
WHY:  A wrong number sends the reader to a different legal requirement.
HOW:  Parse small made-up sections and use a fake server, so no internet is needed.
DOCS: https://www.python-httpx.org/advanced/transports/#mock-transports
"""

from pathlib import Path

import httpx
import pytest

from aerolex.rules.download import WrongPartError, download_part, newest_date
from aerolex.rules.parse import CHOSEN, LostTextError, RuleSection, choose, parse_part


def parse_section(body: str, kind: str = "SECTION") -> RuleSection:
    """Parse one made-up section."""
    address = "{&quot;path&quot;:&quot;/on/_SUBSTITUTE_DATE_/title-14/section-91.1&quot;}"
    content = (
        f'<DIV5 N="91" TYPE="PART"><DIV8 N="91.1" TYPE="{kind}" hierarchy_metadata="{address}">'
        f"<HEAD>91.1 Demo.</HEAD>{body}</DIV8></DIV5>"
    )
    return parse_part(content.encode(), "2026-12-28")[0]


def numbers(*markers: str) -> list[str]:
    """Return the full numbers of paragraphs that start with these markers."""
    body = "".join(f"<P>{marker} Text.</P>" for marker in markers)
    return [paragraph.number for paragraph in parse_section(body).paragraphs]


def test_levels_build_the_full_number() -> None:
    markers = ("(a)", "(1)", "(i)", "(A)", "(<I>1</I>)", "(<I>i</I>)", "(B)", "(2)", "(b)")

    assert numbers(*markers) == [
        "(a)",
        "(a)(1)",
        "(a)(1)(i)",
        "(a)(1)(i)(A)",
        "(a)(1)(i)(A)(1)",
        "(a)(1)(i)(A)(1)(i)",
        "(a)(1)(i)(B)",
        "(a)(2)",
        "(b)",
    ]


@pytest.mark.parametrize(
    ("after_i", "expected"),
    [
        ("(ii)", ["(h)(1)(i)", "(h)(1)(ii)"]),  # Roman numeral
        ("(j)", ["(i)", "(j)"]),  # letter
        ("(1)", ["(i)", "(i)(1)"]),  # letter with its own list
    ],
)
def test_i_can_be_a_letter_or_a_roman_numeral(after_i: str, expected: list[str]) -> None:
    letters = [f"({letter})" for letter in "abcdefgh"]

    assert numbers(*letters, "(1)", "(i)", after_i)[-2:] == expected


def test_two_markers_in_one_paragraph() -> None:
    assert numbers("(a) <I>General.</I> (1)", "(2)") == ["(a)(1)", "(a)(2)"]


def test_text_without_marker_belongs_to_the_paragraph_above() -> None:
    row = "<TABLE><TR><TD>Rest</TD><TD>10 hours</TD></TR></TABLE>"

    section = parse_section(f"<P>(a) See table.</P>{row}<P>More.</P>")

    assert [(item.number, item.text) for item in section.paragraphs[1:]] == [
        ("(a)", "Rest | 10 hours"),
        ("(a)", "More."),
    ]


def test_unusual_numbering_is_not_cited_by_paragraph() -> None:
    assert parse_section("<P>(a) One.</P><P>(b) Two.</P>").exact_numbers
    assert not parse_section("<P>(a) One.</P><P>(d) Four.</P>").exact_numbers
    assert not parse_section("<P>(a) One.</P>", kind="APPENDIX").exact_numbers


def test_address_and_pending_change_are_kept() -> None:
    section = parse_section("<XREF>Amendment published Nov. 10, 2026.</XREF><P>(a) One.</P>")

    assert section.url == "https://www.ecfr.gov/on/2026-12-28/title-14/section-91.1"
    assert section.pending_amendments == ("Amendment published Nov. 10, 2026.",)
    assert len(section.paragraphs) == 1


@pytest.mark.parametrize("body", ["<NEW>Rule text</NEW>", "<DIV><P>(a) One.</P>Rule text</DIV>"])
def test_unknown_text_stops_the_run(body: str) -> None:
    with pytest.raises(LostTextError, match="Rule text"):
        parse_section(body)


def serve(content: bytes) -> httpx.Client:
    """Return a client whose server always answers with this content."""
    return httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=content))
    )


def test_newest_date_is_for_title_14() -> None:
    answer = (
        b'{"titles": [{"number": 13, "up_to_date_as_of": "2020-01-01"},'
        b' {"number": 14, "up_to_date_as_of": "2026-12-28"}]}'
    )

    assert newest_date(serve(answer)) == "2026-12-28"


def test_part_is_saved_under_its_date(tmp_path: Path) -> None:
    path = download_part(serve(b'<DIV5 N="39" TYPE="PART"/>'), "39", "2026-12-28", tmp_path)

    assert path == tmp_path / "2026-12-28" / "part-39.xml"
    assert path.exists()


def test_wrong_part_is_not_saved(tmp_path: Path) -> None:
    with pytest.raises(WrongPartError):
        download_part(serve(b'<DIV5 N="43" TYPE="PART"/>'), "39", "2026-12-28", tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_only_the_chosen_sections_of_part_121_are_kept() -> None:
    example = parse_section("<P>Text.</P>")
    wanted = [example.model_copy(update={"section": name}) for name in CHOSEN["121"]]
    other = example.model_copy(update={"section": "121.1"})
    assert choose([other, *wanted], "121") == wanted
    assert choose([other], "91") == [other]
    with pytest.raises(LostTextError, match="121.380"):
        choose([item for item in wanted if item.section != "121.380"], "121")
