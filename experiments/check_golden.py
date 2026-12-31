"""Check the golden questions against the real AD and rule texts.

Run: python experiments/check_golden.py
Needs the downloaded data. It stops with an error if any question has a problem.
"""

import sys
from collections import Counter

from aerolex.evaluation.golden import (
    check_questions,
    flight_hours,
    load_answer_key,
    load_questions,
)
from aerolex.fleet.synthetic import SyntheticFleetSource
from aerolex.search.search import load_search


def main() -> None:
    """Print the counts and every problem."""
    questions = load_questions()
    search = load_search()
    problems = check_questions(
        questions,
        search.passages,
        search.states,
        load_answer_key(),
        flight_hours(SyntheticFleetSource().load()),
    )
    counts = Counter((item.type.value, item.split.value) for item in questions)
    for kind in dict.fromkeys(item.type.value for item in questions):
        print(f"{kind:18} dev {counts[kind, 'dev']:2}  test {counts[kind, 'test']:2}")
    quotes = sum(len(item.evidence) for item in questions)
    kinds = Counter(claim.kind.value for item in questions for claim in item.claims)
    print(f"Claims: {kinds.total()} ({', '.join(f'{n} {kind}' for kind, n in kinds.items())})")
    results = sum(len(item.due_dates) + len(item.hours) for item in questions)
    print(f"{len(questions)} questions, {quotes} quotes, {results} results calculated again")
    print(f"{len(problems)} problems")
    if problems:
        sys.exit("\n".join(problems))


if __name__ == "__main__":
    main()
