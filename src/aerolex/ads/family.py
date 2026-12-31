"""Decide which ADs concern the Boeing 737-8 family.

WHAT: Gives each AD one answer: yes, no or review, with the reason and quoted words.
WHY:  Searching for "737-8" misses "all Model 737 airplanes" and engine ADs.
      A missed AD is the worst error, so "no" also needs a reason.
HOW:  Check the applicability paragraph with written rules, in a fixed order.
      Whatever no rule can settle goes to a person.
MATH: ADs = yes + no + review
DOCS: https://docs.python.org/3/library/re.html
"""

import re
from collections import Counter
from datetime import date
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from aerolex.ads.build import RECORDS_PATH, AdRecord
from aerolex.ads.download import load_wanted
from aerolex.ads.listing import OUTPUT_FOLDER, write_safely
from aerolex.ads.parse import ParsedAd
from aerolex.text import plain_dashes

FAMILY_PATH = Path("data/processed/ads/family.jsonl")

# Older ADs use another layout. We decided not to read them, so every answer must say so.
COVERED_FROM = date(2012, 1, 1)
COVERAGE_NOTE = (
    "AeroLex covers FAA ADs published since 2017, and ADs from 2012 to 2016 that mention "
    '"Model 737". Older ADs were not checked, and some of them cover all Model 737 airplanes.'
)

# "737-8, -9, and -8200" names three variants, so read the whole list after "737".
VARIANT_LIST = re.compile(r"\b737-\w+(?:(?:,| and| or)+ ?(?:Model )?(?:737)?-\w+)*")
FAMILY_VARIANT = re.compile(r"-(?:8|8200)\b")
EXCEPTION = re.compile(r"\b(?:except|excluding)\b[^.;()]*")
ALL_737 = re.compile(r"\bModel 737 (?:series )?airplanes")
FAMILY_ENGINE = re.compile(r"\bLEAP-1B\w*")
# Only lowercase words before "airplanes" means that no maker is named there.
ANY_AIRPLANE = re.compile(r"\bapplies to [a-z ,-]*\b(?:airplanes|aircraft)\b")
PRODUCT = re.compile(
    r"\b(?:airplane|helicopter|rotorcraft|engine|propeller|glider|sailplane|airship|balloon)s?\b"
)
EQUIPMENT = re.compile(r"\binstalled|\bpart number|\bP/N|\bauxiliary power|\bequipment")


class Answer(StrEnum):
    """Whether an AD concerns the family. "Yes" does not mean every aircraft is affected."""

    YES = "yes"
    NO = "no"
    REVIEW = "review"
    NOT_COVERED = "not covered"  # too old for AeroLex, so we do not know


class FamilyDecision(BaseModel):
    """The answer, the rule that gave it, and the words it is based on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: Answer
    reason: str
    quote: str


class FamilyRecord(BaseModel):
    """The decision for one document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_number: str
    ad_number: str | None
    decision: FamilyDecision


def _decide(answer: Answer, reason: str, quote: str) -> FamilyDecision:
    return FamilyDecision(answer=answer, reason=reason, quote=quote)


def decide_family(ad: ParsedAd | None, published: date) -> FamilyDecision:
    """Return whether this AD concerns the 737-8 family."""
    if ad is None and published < COVERED_FROM:
        return _decide(Answer.NOT_COVERED, f"published before {COVERED_FROM.year}, not read", "")
    if ad is None:
        return _decide(Answer.REVIEW, "not parsed", "")
    text = plain_dashes(
        " ".join(
            block
            for paragraph in ad.paragraphs
            if paragraph.heading.lower().startswith("applicability")
            for block in paragraph.blocks
        )
    )
    for exception in EXCEPTION.finditer(text):
        if any(FAMILY_VARIANT.search(names[0]) for names in VARIANT_LIST.finditer(exception[0])):
            return _decide(Answer.REVIEW, "the family is in an exception", exception[0])
    covered = EXCEPTION.sub("", text)

    for names in VARIANT_LIST.finditer(covered):
        if FAMILY_VARIANT.search(names[0]):
            return _decide(Answer.YES, "names the family", names[0])
    if match := ALL_737.search(covered):
        return _decide(Answer.YES, "covers Model 737 in general", match[0])
    if match := FAMILY_ENGINE.search(covered):
        return _decide(Answer.YES, "covers the LEAP-1B engine", match[0])

    match = ANY_AIRPLANE.search(covered)
    # "The airplanes identified below" is a list, so it is only general if no model follows.
    if match and ("the" not in match[0].split() or "Model" not in covered):
        return _decide(Answer.REVIEW, "covers airplanes in general", match[0])
    product = PRODUCT.search(covered)
    before_product = covered[: product.start()] if product else covered
    if product is None or EQUIPMENT.search(before_product):
        return _decide(Answer.REVIEW, "about equipment that several types can carry", text[:200])
    return _decide(Answer.NO, "names only other products", text[:200])


def main() -> None:
    """Decide for every saved record, save the answers and print a report."""
    documents = load_wanted(max(OUTPUT_FOLDER.glob("listing_*")))
    published = {document.document_number: document.publication_date for document in documents}
    decided = []
    for line in RECORDS_PATH.read_text(encoding="utf-8").splitlines():
        record = AdRecord.model_validate_json(line)
        decided.append(
            FamilyRecord(
                document_number=record.document_number,
                ad_number=record.ad.ad_number if record.ad else None,
                decision=decide_family(record.ad, published[record.document_number]),
            )
        )
    lines = "".join(f"{item.model_dump_json()}\n" for item in decided)
    write_safely(FAMILY_PATH, lines.encode())

    counts = Counter((item.decision.answer, item.decision.reason) for item in decided)
    print(f"{len(decided)} documents")
    for (answer, reason), count in sorted(counts.items()):
        print(f"  {answer}: {count} ({reason})")
    for item in decided:
        if item.decision.reason == "covers airplanes in general":
            print(f"  Review AD {item.ad_number}: {item.decision.quote}")
    print(COVERAGE_NOTE)


if __name__ == "__main__":
    main()
