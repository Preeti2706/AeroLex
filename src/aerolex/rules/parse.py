"""Split regulation parts into sections and numbered paragraphs.

WHAT: Turns the eCFR XML into sections, where every paragraph knows its full number.
WHY:  "14 CFR 91.213(a)(3)(i)" can be checked by a person. "Part 91" cannot.
HOW:  Read the markers (a), (1), (i), (A) in order and keep track of the level. "(i)"
      can be a letter or a Roman numeral, so look at the marker before and after it.
      Stop if any text of the source was not read.
MATH: words in the source = words kept + words of the listed editorial notes
DOCS: https://www.ecfr.gov/developers/documentation/api/v1
"""

import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase
from xml.etree import ElementTree
from xml.etree.ElementTree import Element

from pydantic import BaseModel, ConfigDict

from aerolex.ads.listing import write_safely
from aerolex.rules.download import PARTS, RULES_FOLDER

RULES_PATH = Path("data/processed/rules/rules.jsonl")

# 91.401(b) sends airlines with their own maintenance program to Part 121. The rest of
# Part 121 is about crews, routes and training, which AeroLex does not cover.
CHOSEN = {
    "121": (
        *("121.361", "121.363", "121.365", "121.367", "121.368", "121.369"),
        *("121.371", "121.373", "121.374", "121.375", "121.377", "121.378", "121.379"),
        *("121.380", "121.380a"),  # Subpart L: maintenance
        *("121.563", "121.628"),  # reporting faults, and flying with faulty equipment (MEL)
        *("121.701", "121.703", "121.705", "121.707", "121.709"),  # logs, reports, release
    )
}

ONES = ["", "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix"]
ROMAN = [tens + ones for tens in ("", "x", "xx", "xxx") for ones in ONES][1:]
NUMBERS = [str(number) for number in range(1, 100)]
# The order of the levels in the CFR. A star marks italics, used from the fifth level on.
LEVELS = (
    [*ascii_lowercase, *(letter * 2 for letter in ascii_lowercase)],
    NUMBERS,
    ROMAN,
    list(ascii_uppercase),
    [f"*{number}*" for number in NUMBERS],
    [f"*{number}*" for number in ROMAN],
)
MARKER = re.compile(r"\((\*?[A-Za-z0-9]{1,5}\*?)\)\s*")
TITLE_BEFORE_MARKER = re.compile(r"\*[^*]+\*[.:\u2014 ]*(?=\()")
TEXT_TAGS = (
    {"P", "P2", "PSPACE", "FP", "FP-1", "FP-2", "FP-DASH"}  # paragraphs
    | {"HD1", "HD2", "HD3", "HED", "CAPTION", "TR"}  # headings and tables
)
EDITORIAL_TAGS = {"HEAD", "CITA", "SECAUTH", "APPRO", "SOURCE", "AUTH", "EDNOTE", "XREF"}


class LostTextError(ValueError):
    """Raised when the parser met text that it does not know how to keep."""


class RuleParagraph(BaseModel):
    """One paragraph with its full number, for example "(a)(3)(i)"."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    number: str
    text: str


class RuleSection(BaseModel):
    """One section or appendix, as it was on one date."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    part: str
    section: str
    heading: str
    as_of: str
    url: str
    paragraphs: tuple[RuleParagraph, ...]
    pending_amendments: tuple[str, ...]  # published changes that are not in this text yet
    exact_numbers: bool  # False: the numbering is unusual, so cite only the section


def _text(element: Element, stars: bool = False) -> str:
    """Return the text of an element with single spaces, italics optionally in stars."""
    parts = [element.text or ""]
    for child in element:
        inner = _text(child, stars)
        parts.append(f"*{inner}*" if stars and child.tag == "I" and inner else inner)
        parts.append(child.tail or "")
    return " ".join("".join(parts).split())


def _blocks(element: Element) -> Iterator[tuple[str, Element]]:
    """Yield every element that holds rule text, in order."""
    for child in element:
        if child.tag in TEXT_TAGS:
            yield child.tag, child
        elif child.tag not in EDITORIAL_TAGS:
            if (child.text or "").strip():
                raise LostTextError(f"text directly inside <{child.tag}>: {child.text!r}")
            yield from _blocks(child)
        if (child.tail or "").strip():
            raise LostTextError(f"text after <{child.tag}>: {child.tail!r}")


def _markers(text: str) -> list[str]:
    """Return the markers at the start of a paragraph, such as ["a", "1"]."""
    markers = []
    position = 0
    while match := MARKER.match(text, position):
        markers.append(match[1])
        position = match.end()
        # "(a) General. (1) No person may ..." holds two markers with a title between them.
        if title := TITLE_BEFORE_MARKER.match(text, position):
            position = title.end()
    return markers


def _options(path: list[str], marker: str) -> list[list[str]]:
    """Return every full number that this marker could stand for after this path."""
    options = []
    for level, labels in enumerate(LEVELS[: len(path) + 1]):
        previous = path[level] if level < len(path) else None
        expected = labels[labels.index(previous) + 1] if previous else labels[0]
        if marker == expected:
            options.append([*path[:level], marker])
    return options


def _next_path(path: list[str], marker: str, following: str | None) -> list[str] | None:
    """Return the full number after reading this marker, or None if it does not fit."""
    options = _options(path, marker)
    if len(options) > 1 and following:
        # Two readings are possible, as for (i) after (h)(2): the next marker decides.
        same_level = [
            option for option in options if [*option[:-1], following] in _options(option, following)
        ]
        options = (
            same_level or [option for option in options if _options(option, following)] or options
        )
    return options[-1] if options else None


def _number_paragraphs(blocks: list[tuple[str, Element]]) -> tuple[list[RuleParagraph], bool]:
    """Give every block its full number, and say whether all markers made sense."""
    found = [_markers(_text(element, stars=True)) if tag == "P" else [] for tag, element in blocks]
    sequence = [marker for markers in found for marker in markers]
    paragraphs = []
    path: list[str] = []
    exact = True
    position = 0
    for (tag, element), markers in zip(blocks, found, strict=True):
        for marker in markers:
            position += 1
            following = sequence[position] if position < len(sequence) else None
            new_path = _next_path(path, marker, following)
            if new_path is None:
                exact = False
            else:
                path = new_path
        text = " | ".join(_text(cell) for cell in element) if tag == "TR" else _text(element)
        if text:
            number = "".join(f"({label.strip('*')})" for label in path)
            paragraphs.append(RuleParagraph(number=number, text=text))
    return paragraphs, exact


def parse_part(content: bytes, as_of: str) -> list[RuleSection]:
    """Return every section and appendix of one part."""
    root = ElementTree.fromstring(content)
    sections = []
    for element in root.iter():
        if element.get("TYPE") not in {"SECTION", "APPENDIX"}:
            continue
        paragraphs, exact = _number_paragraphs(list(_blocks(element)))
        path = re.search(r'"path":"([^"]+)"', element.get("hierarchy_metadata", ""))
        if path is None:
            raise LostTextError(f"no address for {element.get('N')}")
        sections.append(
            RuleSection(
                part=root.get("N", ""),
                section=element.get("N", ""),
                heading=_text(element.find("HEAD")),
                as_of=as_of,
                url="https://www.ecfr.gov" + path[1].replace("_SUBSTITUTE_DATE_", as_of),
                paragraphs=tuple(paragraphs),
                pending_amendments=tuple(_text(note) for note in element.iter("XREF")),
                exact_numbers=exact and element.get("TYPE") == "SECTION",
            )
        )
    return sections


def choose(sections: list[RuleSection], part: str) -> list[RuleSection]:
    """Keep the chosen sections of a part, or all if none were chosen."""
    if part not in CHOSEN:
        return sections
    kept = [section for section in sections if section.section in CHOSEN[part]]
    if missing := set(CHOSEN[part]) - {section.section for section in kept}:
        raise LostTextError(f"Part {part} has no section {', '.join(sorted(missing))}")
    return kept


def main() -> None:
    """Parse the newest version of every part, save it and print a report."""
    folder = max(RULES_FOLDER.iterdir())
    sections = []
    for part in PARTS:
        found = choose(parse_part((folder / f"part-{part}.xml").read_bytes(), folder.name), part)
        sections += found
        exact = Counter(section.exact_numbers for section in found if section.paragraphs)
        empty = sum(not section.paragraphs for section in found)
        print(
            f"Part {part}: {len(found)} sections, {exact[True]} with exact paragraph numbers, "
            f"{exact[False]} cited by section only, {empty} reserved"
        )
    for section in sections:
        if section.pending_amendments:
            print(f"  {section.section} will change: {section.pending_amendments[0]}")
    lines = "".join(f"{section.model_dump_json()}\n" for section in sections)
    write_safely(RULES_PATH, lines.encode())
    print(f"{len(sections)} sections as of {folder.name}")


if __name__ == "__main__":
    main()
