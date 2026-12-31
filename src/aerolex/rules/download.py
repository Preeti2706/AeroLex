"""Download the regulation parts that AeroLex explains.

WHAT: Saves 14 CFR Parts 39, 43, 91 and 121 as XML, in a folder named after their date.
WHY:  Rules change. An answer must say which date its text is from, so versions are
      kept side by side and never overwritten.
HOW:  Ask the eCFR for its newest complete date, then request each part for that date.
      Check that each file is the part we asked for before saving it.
MATH: parts saved = parts wanted
DOCS: https://www.ecfr.gov/developers/documentation/api/v1
"""

import logging
from pathlib import Path
from xml.etree import ElementTree

import httpx

from aerolex.ads.listing import get_with_retry, write_safely

API_URL = "https://www.ecfr.gov/api/versioner/v1"
RULES_FOLDER = Path("data/raw/ecfr/title-14")
TITLE = 14
PARTS = {
    "39": "Airworthiness Directives",
    "43": "Maintenance, preventive maintenance, rebuilding, and alteration",
    "91": "General operating and flight rules",
    "121": "Airline operations; only the maintenance sections are used",
}


class WrongPartError(RuntimeError):
    """Raised when the server returns something other than the requested part."""


def newest_date(client: httpx.Client) -> str:
    """Return the newest date for which the eCFR has the complete title."""
    titles = get_with_retry(client, f"{API_URL}/titles.json").json()["titles"]
    return next(title["up_to_date_as_of"] for title in titles if title["number"] == TITLE)


def download_part(client: httpx.Client, part: str, as_of: str, folder: Path) -> Path:
    """Download, check and save one part as it was on this date."""
    url = f"{API_URL}/full/{as_of}/title-{TITLE}.xml"
    content = get_with_retry(client, url, {"part": part}).content
    root = ElementTree.fromstring(content)
    if root.get("TYPE") != "PART" or root.get("N") != part:
        raise WrongPartError(f"asked for part {part}, received {root.get('TYPE')} {root.get('N')}")
    path = folder / as_of / f"part-{part}.xml"
    write_safely(path, content)
    return path


def main() -> None:
    """Download every part for the newest date."""
    with httpx.Client(timeout=60) as client:
        as_of = newest_date(client)
        print(f"14 CFR as of {as_of}")
        for part, name in PARTS.items():
            path = download_part(client, part, as_of, RULES_FOLDER)
            print(f"  Part {part} ({name}): {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
