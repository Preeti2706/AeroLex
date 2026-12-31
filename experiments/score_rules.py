"""Score the rules engine against the answer key of the synthetic fleet.

WHAT: Counts missed ADs, false alarms and wrong work states.
WHY:  A missed AD is the worst error, so it is reported first and on its own.
HOW:  Check every rule against the downloaded AD, decide all 192 cases, then compare
      with the key. The engine never reads the key.
MATH: recall = applicable ADs found / applicable ADs in the key
DOCS: https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-f-measure-metrics

The fleet is SYNTHETIC and the cases were planted by us. The scores show whether the
code does what we meant. They are not an estimate for a real airline.
"""

import csv
import sys

from aerolex.ads.build import RECORDS_PATH, AdRecord
from aerolex.ads.versions import STATES_PATH, AdState
from aerolex.engine.ad_rules import RULES, check_rules
from aerolex.engine.decide import Decision, decide_fleet
from aerolex.engine.outcomes import Applies, WorkState
from aerolex.fleet.synthetic import ANSWERS_PATH, AS_OF, Answer, SyntheticFleetSource


def read_answers() -> dict[tuple[str, str], Answer]:
    """Read the committed answer key."""
    with ANSWERS_PATH.open(encoding="utf-8", newline="") as file:
        rows = [{k: v or None for k, v in row.items()} for row in csv.DictReader(file)]
    answers = [Answer.model_validate(row) for row in rows]
    return {(a.aircraft_id, a.ad_number): a for a in answers}


def agrees(decision: Decision, answer: Answer) -> bool:
    """Compare every part of the answer, including the due date."""
    fields = ("applies", "work", "due_date", "due_hours")
    return all(getattr(decision, name) == getattr(answer, name) for name in fields)


def main() -> int:
    """Print the scores and every difference. Return 1 if there is a difference."""
    with RECORDS_PATH.open(encoding="utf-8") as file:
        wanted = {rule.document_number for rule in RULES}
        lines = [line for line in file if any(number in line for number in wanted)]
    records = [AdRecord.model_validate_json(line) for line in lines]
    with STATES_PATH.open(encoding="utf-8") as file:
        check_rules(RULES, records, [AdState.model_validate_json(line) for line in file])
    print(f"Quotes checked in the AD text: {sum(len(rule.quotes()) for rule in RULES)}")

    decisions = decide_fleet(SyntheticFleetSource().load(), RULES, AS_OF)
    key = read_answers()
    pairs = [(d, key.pop((d.aircraft_id, d.ad_number))) for d in decisions]
    if key:
        raise ValueError(f"No decision for {len(key)} answers")

    applicable = [d for d, a in pairs if a.applies is Applies.YES]
    others = [d for d, a in pairs if a.applies is Applies.NO]
    unclear = [d for d, a in pairs if a.applies is Applies.UNKNOWN]
    overdue = [d for d, a in pairs if a.work is WorkState.OVERDUE]
    print("SYNTHETIC fleet, planted cases")
    found = sum(d.applies is Applies.YES for d in applicable)
    print(f"  Applicable ADs found: {found} of {len(applicable)}")
    print(f"  Missed (said not applicable): {sum(d.applies is Applies.NO for d in applicable)}")
    print(f"  False alarms: {sum(d.applies is Applies.YES for d in others)} of {len(others)}")
    kept = sum(d.applies is Applies.UNKNOWN for d in unclear)
    print(f"  Unknown kept as unknown: {kept} of {len(unclear)}")
    late = sum(d.work is WorkState.OVERDUE for d in overdue)
    print(f"  Overdue work found: {late} of {len(overdue)}")

    wrong = [(d, a) for d, a in pairs if not agrees(d, a)]
    deciding = [(d, a) for d, a in pairs if a.decides]
    good = sum(agrees(d, a) for d, a in deciding)
    print(f"  Whole answer right: {len(pairs) - len(wrong)} of {len(pairs)}")
    print(f"  Whole answer right, planted difficulty only: {good} of {len(deciding)}")
    for d, a in wrong:
        print(f"\n{d.aircraft_id} AD {d.ad_number} ({a.case})")
        print(f"  key:    {a.applies}, {a.work}, {a.due_date or a.due_hours}: {a.reason}")
        print(f"  engine: {d.applies}, {d.work}, {d.due_date or d.due_hours}: {d.why_work}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
