"""Compare the hand-checked sample with AeroLex's answers.

WHAT: Reports how often AeroLex agrees with the reviewer, for each group separately.
WHY:  This is the first measurement of Phase 2 against a person instead of our own rules.
HOW:  Refuse to show anything until every row is filled in, so the review stays blind.
      Give every rate with its sample size and a 95% interval.
MATH: Wilson interval = (p + z^2/2n +- z * sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n), z = 1.96
DOCS: https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm
"""

import csv
import math
from collections import defaultdict

from sample_for_review import REVIEW_PATH

from aerolex.ads.build import RECORDS_PATH, AdRecord
from aerolex.ads.family import FAMILY_PATH, FamilyRecord
from aerolex.ads.versions import Kind, find_links

ALLOWED = {"yes", "no", "unsure"}


def wilson_interval(errors: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return the 95% range in which the true error rate probably lies."""
    rate = errors / total
    middle = rate + z**2 / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    return max(0.0, (middle - spread) / scale), min(1.0, (middle + spread) / scale)


def print_rate(name: str, errors: int, total: int) -> None:
    """Print one error rate with its sample size and interval."""
    if total == 0:
        print(f"  {name}: no rows to compare")
        return
    low, high = wilson_interval(errors, total)
    print(f"  {name}: {errors} of {total} wrong, 95% interval {low:.1%} to {high:.1%}")


def main() -> None:
    """Check that the review is complete, then compare it with AeroLex."""
    with REVIEW_PATH.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    unfinished = [
        row["row"]
        for row in rows
        if row["concerns_737_8"].strip().lower() not in ALLOWED
        or not row["replaced_count"].strip().isdigit()
    ]
    if unfinished:
        raise SystemExit(f"{len(unfinished)} rows are not finished: {', '.join(unfinished)}")

    answers = {}
    for line in FAMILY_PATH.read_text(encoding="utf-8").splitlines():
        item = FamilyRecord.model_validate_json(line)
        answers[item.document_number] = item.decision.answer
    replaced = {}
    for line in RECORDS_PATH.read_text(encoding="utf-8").splitlines():
        record = AdRecord.model_validate_json(line)
        replaced[record.document_number] = sum(
            link.kind is not Kind.AFFECTS for link in find_links(record)
        )

    compared: dict[str, list[bool]] = defaultdict(list)
    differences = []
    unsure = []
    for row in rows:
        document, person = row["document"], row["concerns_737_8"].strip().lower()
        answer = answers[document]
        if person == "unsure":
            unsure.append(row["row"])
        else:
            mentions = answer == "no" and "737" in row["applicability"]
            group = f"AeroLex said {answer}{', text mentions 737' if mentions else ''}"
            compared[group].append(person != answer)
            if person != answer:
                differences.append(f"row {row['row']} ({document}): you {person}, AeroLex {answer}")
        count = int(row["replaced_count"])
        compared["replaced ADs"].append(count != replaced[document])
        if count != replaced[document]:
            differences.append(
                f"row {row['row']} ({document}): you count {count} replaced ADs, "
                f"AeroLex {replaced[document]}"
            )

    print(f"{len(rows)} rows, {len(unsure)} unsure: {', '.join(unsure) or 'none'}")
    for name, errors in sorted(compared.items()):
        print_rate(name, sum(errors), len(errors))
    print(f"Differences to look at: {len(differences)}")
    for difference in differences:
        print(f"  {difference}")


if __name__ == "__main__":
    main()
