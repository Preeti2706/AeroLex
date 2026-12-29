"""Pick a random sample of ADs for a person to check by hand.

WHAT: Writes 100 ADs to a CSV file with empty columns for the reviewer.
WHY:  Our tests only prove that the code follows our rules. A person has to check
      that the rules are right.
HOW:  Sample three groups separately and mix the rows. AeroLex's own answers are
      left out, because a reviewer who sees an answer tends to agree with it.
MATH: if 0 of n rows are wrong, the true error rate is below about 3/n (95% confidence)
DOCS: https://docs.python.org/3/library/random.html#random.Random
"""

import csv
import random
from pathlib import Path

from aerolex.ads.build import RECORDS_PATH, AdRecord
from aerolex.ads.download import load_wanted
from aerolex.ads.family import FAMILY_PATH, Answer, FamilyRecord
from aerolex.ads.listing import OUTPUT_FOLDER
from aerolex.ads.parse import ParsedAd

REVIEW_PATH = Path("evals/datasets/phase2_review.csv")
SEED = 2026
SAMPLE_SIZES = {"yes": 20, "no, but mentions 737": 30, "no": 50}


def text_under(ad: ParsedAd, heading: str) -> str:
    """Return the text of every paragraph whose heading starts with this word."""
    return "\n".join(
        block
        for paragraph in ad.paragraphs
        if paragraph.heading.lower().startswith(heading)
        for block in paragraph.blocks
    )


def main() -> None:
    """Write the review file, but never over an existing one."""
    if REVIEW_PATH.exists():
        raise SystemExit(f"{REVIEW_PATH} exists and may contain your answers. Nothing changed.")

    answers = {}
    for line in FAMILY_PATH.read_text(encoding="utf-8").splitlines():
        item = FamilyRecord.model_validate_json(line)
        answers[item.document_number] = item.decision.answer

    groups: dict[str, list[ParsedAd]] = {name: [] for name in SAMPLE_SIZES}
    for line in RECORDS_PATH.read_text(encoding="utf-8").splitlines():
        ad = AdRecord.model_validate_json(line).ad
        if ad is None or answers[ad.document_number] is Answer.REVIEW:
            continue
        if answers[ad.document_number] is Answer.YES:
            groups["yes"].append(ad)
        elif "737" in text_under(ad, "applicability"):
            groups["no, but mentions 737"].append(ad)
        else:
            groups["no"].append(ad)

    generator = random.Random(SEED)
    chosen = []
    for name, size in SAMPLE_SIZES.items():
        print(f"{name}: {size} of {len(groups[name])}")
        chosen += generator.sample(groups[name], size)
    generator.shuffle(chosen)

    documents = load_wanted(max(OUTPUT_FOLDER.glob("listing_*")))
    links = {document.document_number: document.pdf_url for document in documents}
    REVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REVIEW_PATH.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["row", "document", "title", "pdf", "applicability", "affected_ads"]
            + ["concerns_737_8", "replaced_count", "notes"]
        )
        for row, ad in enumerate(chosen, start=1):
            writer.writerow(
                [row, ad.document_number, ad.title_line, links[ad.document_number]]
                + [text_under(ad, "applicability"), text_under(ad, "affected"), "", "", ""]
            )
    print(f"{len(chosen)} rows written to {REVIEW_PATH}")


if __name__ == "__main__":
    main()
