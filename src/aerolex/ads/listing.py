"""List every final rule that changes 14 CFR Part 39, where the FAA publishes ADs.

WHAT: Saves the basic details of each rule: number, title, dates and text links.
WHY:  We cannot notice a missing AD later unless we first know how many exist.
HOW:  Ask the Federal Register one year at a time, because one search stops at
      10,000 results. Stop with an error if any year is incomplete.
MATH: for every year, unique documents received = count promised by the server
DOCS: https://www.federalregister.gov/developers/documentation/api/v1
"""

import logging
import time
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

API_URL = "https://www.federalregister.gov/api/v1/documents.json"
FIRST_YEAR = 1994  # the source has no Part 39 rules before this
OUTPUT_FOLDER = Path("data/raw/federal_register")
PAGE_SIZE = 1000  # larger than any single year so far (highest: 725 in 1998)
MAX_ATTEMPTS = 4
TEMPORARY_ERRORS = {429, 500, 502, 503, 504}

PART_39_RULES = {
    "conditions[cfr][title]": "14",
    "conditions[cfr][part]": "39",
    "conditions[type][]": "RULE",
}
OLDER_737_RULES = {
    "conditions[publication_date][lte]": "2016-12-31",
    "conditions[term]": '"Model 737"',
}


class IncompleteListingError(RuntimeError):
    """Raised when we received fewer documents than the server promised."""


class RuleDocument(BaseModel):
    """Basic details of one Federal Register rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_number: str
    title: str
    action: str | None
    publication_date: date
    effective_on: date | None
    full_text_xml_url: str | None
    raw_text_url: str | None
    pdf_url: str | None


class Listing(BaseModel):
    """The answer to one search, with the search itself kept for reference."""

    filters: dict[str, str]
    fetched_on: date
    documents: list[RuleDocument]


def get_with_retry(
    client: httpx.Client, url: str, params: dict[str, Any] | None = None
) -> httpx.Response:
    """Request one address, waiting and retrying when the problem is temporary."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.get(url, params=params)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as error:
            if error.response.status_code not in TEMPORARY_ERRORS or attempt == MAX_ATTEMPTS:
                raise
            problem = f"status {error.response.status_code}"
        except httpx.TransportError as error:
            if attempt == MAX_ATTEMPTS:
                raise
            problem = type(error).__name__
        wait = 2**attempt
        logger.warning("Attempt %d failed (%s), waiting %d seconds", attempt, problem, wait)
        time.sleep(wait)
    raise AssertionError("unreachable")


def fetch_listing(client: httpx.Client, filters: dict[str, str]) -> Listing:
    """Run one search over Part 39 rules and prove that the answer is complete."""
    params = {
        **PART_39_RULES,
        **filters,
        "fields[]": list(RuleDocument.model_fields),
        "per_page": PAGE_SIZE,
    }
    data = get_with_retry(client, API_URL, params).json()
    documents = [RuleDocument(**item) for item in data.get("results", [])]

    promised = data["count"]
    received = len({document.document_number for document in documents})
    if received != promised:
        raise IncompleteListingError(f"{filters}: received {received} of {promised} documents")
    return Listing(filters=filters, fetched_on=date.today(), documents=documents)


def write_safely(path: Path, content: bytes) -> None:
    """Write a file so that an interrupted run never leaves half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def save_listing(listing: Listing, path: Path) -> None:
    """Save the listing as readable JSON."""
    write_safely(path, listing.model_dump_json(indent=2).encode("utf-8"))


def main() -> None:
    """Download all listings into a folder named after today's date."""
    today = date.today()
    folder = OUTPUT_FOLDER / f"listing_{today}"
    searches = {
        f"rules_{year}": {"conditions[publication_date][year]": str(year)}
        for year in range(FIRST_YEAR, today.year + 1)
    }
    searches["older_737"] = OLDER_737_RULES

    with httpx.Client(timeout=30) as client:
        for name, filters in searches.items():
            listing = fetch_listing(client, filters)
            save_listing(listing, folder / f"{name}.json")
            with_xml = sum(document.full_text_xml_url is not None for document in listing.documents)
            print(f"{name}: {len(listing.documents):>4} documents, {with_xml:>4} with XML")
            time.sleep(0.5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
