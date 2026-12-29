"""Download the full text of every AD document we need.

WHAT: Saves one file per document: XML where it exists, plain text otherwise.
WHY:  Every later answer quotes this text, so a missing or damaged file means
      a missing or wrong AD.
HOW:  Skip files already saved, so a stopped run continues where it ended.
      Check each file before saving it, and list every document that failed.
MATH: documents wanted = documents saved + problems listed
DOCS: https://www.python-httpx.org/quickstart/
"""

import logging
import time
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

import httpx

from aerolex.ads.listing import (
    OUTPUT_FOLDER,
    Listing,
    RuleDocument,
    get_with_retry,
    write_safely,
)
from aerolex.text import plain_dashes

TEXT_FOLDER = OUTPUT_FOLDER / "text"
FULL_TEXT_FROM = date(2017, 1, 1)

# Documents a person has looked at and accepted as missing. Printed on every run.
KNOWN_GAPS = {
    "00-6491": "AD of 2000 for Model 737-100 to -500; the source has a PDF but no text",
}


class UnusableTextError(RuntimeError):
    """Raised when one document has no usable text. Other documents can continue."""


def load_wanted(listing_folder: Path) -> list[RuleDocument]:
    """Return every document from 2017 onwards, plus the older 737 documents."""
    wanted: dict[str, RuleDocument] = {}
    for path in sorted(listing_folder.glob("*.json")):
        listing = Listing.model_validate_json(path.read_text(encoding="utf-8"))
        for document in listing.documents:
            if path.stem == "older_737" or document.publication_date >= FULL_TEXT_FROM:
                wanted[document.document_number] = document
    return list(wanted.values())


def text_path(document: RuleDocument, folder: Path) -> Path:
    """Return where the text of this document is stored."""
    suffix = ".xml" if document.full_text_xml_url else ".txt"
    return folder / f"{document.document_number}{suffix}"


def download_text(client: httpx.Client, document: RuleDocument, folder: Path) -> None:
    """Download, check and save the text of one document."""
    url = document.full_text_xml_url or document.raw_text_url
    if url is None:
        raise UnusableTextError("the listing gives no text link")
    try:
        response = get_with_retry(client, url)
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 404:
            raise UnusableTextError("the text link does not exist (404)") from error
        raise

    if document.document_number not in plain_dashes(response.text):
        raise UnusableTextError("the text does not contain its own document number")
    path = text_path(document, folder)
    if path.suffix == ".xml":
        try:
            ElementTree.fromstring(response.content)
        except ElementTree.ParseError as error:
            raise UnusableTextError(f"the XML is damaged: {error}") from error
    write_safely(path, response.content)


def main() -> None:
    """Download everything that is not saved yet and report the result."""
    everything = load_wanted(max(OUTPUT_FOLDER.glob("listing_*")))
    wanted = [document for document in everything if document.document_number not in KNOWN_GAPS]
    waiting = [document for document in wanted if not text_path(document, TEXT_FOLDER).exists()]
    print(f"{len(wanted)} wanted, {len(wanted) - len(waiting)} already saved")

    problems: dict[str, str] = {}
    with httpx.Client(timeout=30) as client:
        for position, document in enumerate(waiting, start=1):
            try:
                download_text(client, document, TEXT_FOLDER)
            except UnusableTextError as error:
                problems[document.document_number] = str(error)
            if position % 100 == 0:
                print(f"{position} of {len(waiting)} done")
            time.sleep(0.2)

    print(f"{len(wanted) - len(problems)} of {len(wanted)} documents saved")
    for number, reason in KNOWN_GAPS.items():
        print(f"  Known gap {number}: {reason}")
    for number, problem in problems.items():
        print(f"  {number}: {problem}")
    if problems:
        raise SystemExit("Not complete. Handle the documents above before continuing.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
