"""Parse every saved AD and mark each one as accepted, flagged or refused.

WHAT: Writes one record per document to ads.jsonl and prints a report.
WHY:  A refused document is easy to notice. A wrong one that looks fine is not,
      so every AD is also checked against a second source: its own page header.
HOW:  Parse each document, compare AD numbers, then look for AD numbers that
      appear in more than one document. Nothing is repaired or dropped here.
MATH: documents wanted = accepted + flagged + refused
DOCS: https://jsonlines.org/
"""

import re
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path
from xml.etree import ElementTree

from pydantic import BaseModel, ConfigDict, computed_field

from aerolex.ads.corrections import CORRECTIONS, check_sources, correct_number
from aerolex.ads.download import KNOWN_GAPS, TEXT_FOLDER, load_wanted, text_path
from aerolex.ads.listing import OUTPUT_FOLDER, write_safely
from aerolex.ads.parse import ParsedAd, UnparsedAdError, parse_ad
from aerolex.text import plain_dashes

RECORDS_PATH = Path("data/processed/ads/ads.jsonl")


class Status(StrEnum):
    """How far a record can be trusted."""

    ACCEPTED = "accepted"
    FLAGGED = "flagged"  # usable only after a person has looked at the problems
    REFUSED = "refused"  # not split into paragraphs


class AdRecord(BaseModel):
    """One document, its parsed AD if there is one, and every problem found."""

    model_config = ConfigDict(frozen=True)

    document_number: str
    header: str  # docket and AD number, as printed at the top of the document
    action: str  # for example "Final rule; correction."
    ad: ParsedAd | None
    problems: tuple[str, ...]

    @computed_field
    @property
    def status(self) -> Status:
        """Return the status that follows from the other fields."""
        if self.ad is None:
            return Status.REFUSED
        return Status.FLAGGED if self.problems else Status.ACCEPTED


def _text_of(root: ElementTree.Element, tag: str) -> str:
    """Return the text of every element with this tag, with single spaces."""
    return " ".join(" ".join("".join(item.itertext()).split()) for item in root.iter(tag))


def _header_confirms(ad_number: str, header: str) -> bool:
    """Return whether the header shows exactly this AD number and revision."""
    compact = plain_dashes(header).replace(" ", "")
    return re.search(rf"{re.escape(ad_number)}(?!\d|R\d)", compact) is not None


def build_record(path: Path) -> AdRecord:
    """Parse one saved document and list its problems."""
    content = path.read_bytes()
    if path.suffix != ".xml":
        problem = "plain text, which the parser does not read yet"
        return AdRecord(
            document_number=path.stem, header="", action="", ad=None, problems=(problem,)
        )

    root = ElementTree.fromstring(content)
    header = _text_of(root, "DEPDOC")
    problems = []
    try:
        ad = parse_ad(path.stem, content)
    except UnparsedAdError as error:
        ad = None
        problems.append(str(error))
    else:
        if ad.irregular_letters:
            problems.append("paragraph letters are skipped or repeated")
        ad, note = correct_number(ad, CORRECTIONS)
        if note:
            problems.append(note)
        elif not _header_confirms(ad.ad_number, header):
            problems.append(f"title says AD {ad.ad_number}, but the header says {header}")

    return AdRecord(
        document_number=path.stem,
        header=header,
        action=_text_of(root, "ACT").removeprefix("ACTION:").strip(),
        ad=ad,
        problems=tuple(problems),
    )


def flag_shared_numbers(records: list[AdRecord]) -> list[AdRecord]:
    """Add a problem to every AD whose number also appears in another document."""
    documents: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if record.ad:
            documents[record.ad.ad_number].append(record.document_number)

    result = []
    for record in records:
        same = documents[record.ad.ad_number] if record.ad else []
        others = [number for number in same if number != record.document_number]
        if others:
            problem = f"same AD number in {', '.join(others)}"
            record = record.model_copy(update={"problems": (*record.problems, problem)})
        result.append(record)
    return result


def main() -> None:
    """Build all records, save them and report every kind of problem."""
    check_sources(CORRECTIONS, TEXT_FOLDER)
    wanted = load_wanted(max(OUTPUT_FOLDER.glob("listing_*")))
    paths = [
        text_path(document, TEXT_FOLDER)
        for document in wanted
        if document.document_number not in KNOWN_GAPS
    ]
    records = flag_shared_numbers([build_record(path) for path in paths])

    lines = "".join(f"{record.model_dump_json()}\n" for record in records)
    write_safely(RECORDS_PATH, lines.encode())

    counts = Counter(record.status for record in records)
    print(f"{len(records)} documents, {len(KNOWN_GAPS)} known gap not included")
    for status in Status:
        print(f"  {status}: {counts[status]}")
    print("Flagged:")
    for record in records:
        if record.status is Status.FLAGGED:
            print(f"  {record.document_number}: {'; '.join(record.problems)}")
    print("Refused:")
    reasons = Counter(
        problem.split(":")[0]
        for record in records
        if record.status is Status.REFUSED
        for problem in record.problems
    )
    for reason, count in reasons.most_common():
        print(f"  {count}: {reason}")


if __name__ == "__main__":
    main()
