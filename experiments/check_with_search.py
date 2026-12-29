"""Compare our 737-8 decisions with the Federal Register's own search.

WHAT: Lists ADs that the official search finds but our rules did not mark "yes".
WHY:  Our rules and our tests come from the same people, so they can share a blind
      spot. The search engine was built by someone else.
HOW:  Search for several phrases, then compare the results with family.jsonl.
      A difference is not always an error, so a person reads each one.
MATH: search results = yes + no + review + not in our data
DOCS: https://www.federalregister.gov/developers/documentation/api/v1
"""

from datetime import date

import httpx

from aerolex.ads.download import load_wanted
from aerolex.ads.family import FAMILY_PATH, Answer, FamilyRecord
from aerolex.ads.listing import OUTPUT_FOLDER, fetch_listing

FIRST_DAY = date(2017, 1, 1)  # we have the full text of every rule from this day
PHRASES = (
    "737-8",
    "737-8200",
    "737 MAX",
    "LEAP-1B",
    "Model 737 airplanes",
    "Model 737 series airplanes",
)


def main() -> None:
    """Search for each phrase and print every difference."""
    listing_folder = max(OUTPUT_FOLDER.glob("listing_*"))
    period = {
        "conditions[publication_date][gte]": str(FIRST_DAY),
        "conditions[publication_date][lte]": listing_folder.name.removeprefix("listing_"),
    }
    found: dict[str, str] = {}
    with httpx.Client(timeout=30) as client:
        for phrase in PHRASES:
            listing = fetch_listing(client, {**period, "conditions[term]": f'"{phrase}"'})
            print(f'"{phrase}": {len(listing.documents)} documents')
            found |= {item.document_number: item.title for item in listing.documents}

    decisions = {}
    for line in FAMILY_PATH.read_text(encoding="utf-8").splitlines():
        item = FamilyRecord.model_validate_json(line)
        decisions[item.document_number] = item
    groups: dict[str, list[str]] = {name: [] for name in (*Answer, "not in our data")}
    for number in sorted(found):
        known = decisions.get(number)
        groups[known.decision.answer if known else "not in our data"].append(number)
    print(f"{len(found)} different documents:")
    for name, numbers in groups.items():
        print(f"  {name}: {len(numbers)}")

    recent = {
        document.document_number
        for document in load_wanted(listing_folder)
        if document.publication_date >= FIRST_DAY
    }
    ours = {n for n in recent & set(decisions) if decisions[n].decision.answer is Answer.YES}
    print(f"Our yes: {len(ours)}, not found by the search: {sorted(ours - set(found)) or 'none'}")

    print("Read these, because the search found them and we did not say yes:")
    for number in groups[Answer.NO] + groups[Answer.REVIEW] + groups["not in our data"]:
        known = decisions.get(number)
        text = known.decision.quote if known and known.decision.quote else found[number]
        print(f"  {number}: {text[:200]}")


if __name__ == "__main__":
    main()
