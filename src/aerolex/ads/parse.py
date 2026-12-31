"""Split the XML of an AD into its lettered paragraphs.

WHAT: Finds the AD number and returns paragraphs (a), (b), (c) and so on.
WHY:  Answers must cite an exact paragraph, and code needs the applicability and
      compliance paragraphs separately. Fixed-size chunks would cut them apart.
HOW:  Read the text in order. Paragraph (a) marks the start, each lettered
      heading opens a new paragraph, and the signature marks the end.
      Refuse a document without the basics, and note irregular lettering.
MATH: letters found should equal (a), (b), (c) ... with no gap or repeat
DOCS: https://docs.python.org/3/library/xml.etree.elementtree.html
"""

import re
from collections.abc import Iterator
from string import ascii_lowercase
from xml.etree import ElementTree
from xml.etree.ElementTree import Element

from pydantic import BaseModel, ConfigDict

from aerolex.text import plain_dashes

LETTERS = [*ascii_lowercase, *(letter * 2 for letter in ascii_lowercase), "end"]  # a-z, aa-zz
HEADING = re.compile(r"\(([a-z]{1,2})\) ?(.*)")
AD_NUMBER = re.compile(r"(?:AD )?(\d{2,4}-\d{2}-\d{2})(?: ?(R\d))?\b")
MAX_HEADING_LENGTH = 100
TEXT_TAGS = {"P", "FP", "HD", "LI", "TTITLE", "TDESC", "TNOTE"}  # LI: list item, T...: table text
FIGURE_NOTE = "[Figure not included: "  # marks the place of a picture we cannot read


class UnparsedAdError(ValueError):
    """Raised when a document does not have the expected AD structure."""


class AdParagraph(BaseModel):
    """One lettered paragraph, with its text blocks in the original order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    letter: str
    heading: str
    blocks: tuple[str, ...]

    @property
    def figure_count(self) -> int:
        """Return how many pictures this paragraph has that we cannot read."""
        return sum(block.startswith(FIGURE_NOTE) for block in self.blocks)


class ParsedAd(BaseModel):
    """One AD split into paragraphs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_number: str
    ad_number: str
    title_line: str
    paragraphs: tuple[AdParagraph, ...]
    irregular_letters: bool  # the source skips or repeats a letter, so check citations

    def figure_warning(self) -> str | None:
        """Return a warning that names every paragraph with unread pictures, or None."""
        found = [
            f"({paragraph.letter}): {paragraph.figure_count}"
            for paragraph in self.paragraphs
            if paragraph.figure_count
        ]
        if not found:
            return None
        return (
            f"AD {self.ad_number} contains figures that AeroLex cannot read. "
            f"Figures per paragraph: {', '.join(found)}. "
            "They may contain required instructions, so open the official document."
        )


def _clean(element: Element) -> str:
    """Return all text inside an element with single spaces."""
    return " ".join("".join(element.itertext()).split())


def _blocks(element: Element) -> Iterator[tuple[str, str]]:
    """Yield (tag, text) for every text block, table row and figure, in order."""
    for child in element:
        if child.tag in TEXT_TAGS:
            yield child.tag, _clean(child)
        elif child.tag in {"BOXHD", "ROW"}:  # column headings and rows of a table
            yield "ROW", " | ".join(_clean(cell) for cell in child)
        elif child.tag in {"GPH", "MATH"}:  # pictures, sometimes stored as a formula
            yield "GPH", f"{FIGURE_NOTE}{_clean(child)}]"
        elif child.tag == "SIG":
            yield "SIG", ""
        else:
            yield from _blocks(child)


def _looks_like_heading(text: str) -> bool:
    """Return whether text without a heading tag still reads like a heading."""
    return len(text) <= MAX_HEADING_LENGTH and text[:1].isupper() and text[-1] not in ".,;:"


def _find_headings(blocks: list[tuple[str, str]]) -> dict[int, re.Match[str]]:
    """Return the lettered headings by position, including those with a wrong tag."""
    matches = {
        index: match
        for index, (tag, text) in enumerate(blocks)
        if tag in {"HD", "P"} and (match := HEADING.fullmatch(text)) and match[1] in LETTERS
    }
    tagged = {match[1] for index, match in matches.items() if blocks[index][0] == "HD"}
    headings = {}
    expected = "a"
    for index, match in matches.items():
        letter, title = match.groups()
        # Without the tag, accept only the next letter, and only if no tagged heading has it.
        untagged = letter == expected and letter not in tagged and _looks_like_heading(title)
        if blocks[index][0] == "HD" or untagged:
            headings[index] = match
            expected = LETTERS[LETTERS.index(letter) + 1]
    return headings


def _find_ad_number(lines: list[str]) -> tuple[str, str]:
    """Return the AD number and its title line, searching upwards from paragraph (a)."""
    for line in reversed(lines):
        if number := AD_NUMBER.match(plain_dashes(line)):
            return "".join(part for part in number.groups() if part), line
    raise UnparsedAdError(f"no AD number above paragraph (a): {lines}")


def parse_ad(document_number: str, content: bytes) -> ParsedAd:
    """Split one AD into paragraphs, or raise UnparsedAdError with the reason."""
    blocks = []
    for tag, text in _blocks(ElementTree.fromstring(content)):
        if tag == "SIG":
            break
        if text:
            blocks.append((tag, text))

    headings = _find_headings(blocks)
    start = next((index for index, match in headings.items() if match[1] == "a"), None)
    if start is None:
        raise UnparsedAdError("no paragraph (a)")
    # The title is normally the line above (a), but is sometimes split into two lines.
    ad_number, title_line = _find_ad_number([text for _, text in blocks[max(0, start - 2) : start]])

    positions = [index for index in headings if index >= start]
    paragraphs = []
    for position, following in zip(positions, [*positions[1:], len(blocks)], strict=True):
        paragraphs.append(
            AdParagraph(
                letter=headings[position][1],
                heading=headings[position][2],
                blocks=tuple(text for _, text in blocks[position + 1 : following]),
            )
        )
    if not any(item.heading.lower().startswith("applicability") for item in paragraphs):
        raise UnparsedAdError("no applicability paragraph")

    letters = [item.letter for item in paragraphs]
    return ParsedAd(
        document_number=document_number,
        ad_number=ad_number,
        title_line=title_line,
        paragraphs=tuple(paragraphs),
        irregular_letters=letters != LETTERS[: len(letters)],
    )
