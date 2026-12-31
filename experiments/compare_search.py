"""Compare ways of keyword search on questions with known answers.

WHAT: Hit rate and ranking quality of several BM25 versions.
WHY:  Only what wins on the dev questions goes into `src/`.
HOW:  Rank passages, keep the best one per AD or rule, and look where the right answer
      is. A replaced AD counts as the AD that replaced it. Test questions are shown only
      with --test, and are not used to choose.
MATH: hit@k = questions with a right answer in the first k / questions
      MRR = mean of 1 / rank of the first right answer (0 if not in the first 10)
DOCS: https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html
"""

import csv
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from score_review import wilson_interval

from aerolex.search.keywords import KeywordIndex
from aerolex.search.passages import Passage, load_passages
from aerolex.search.search import load_search

QUESTIONS_PATH = Path("evals/datasets/search_questions.csv")

VERSIONS: dict[str, Callable[[Passage], str]] = {
    "text only": lambda p: p.text,
    "+ heading and number": lambda p: f"{p.source} {p.heading} {p.text}",
    "+ what the AD is about": lambda p: f"{p.source} {p.heading} {p.text} {p.about}",
}


def ranking(scores: dict[int, float], passages: list[Passage]) -> list[str]:
    """Return the sources from best to worst, each once."""
    best: dict[str, float] = defaultdict(float)
    for index, score in scores.items():
        passage = passages[index]
        for source in passage.current_ads or (passage.source,):
            best[source] = max(best[source], score)
    return sorted(best, key=lambda source: (-best[source], source))


def main() -> None:
    """Print the scores of every version and the questions that the best one misses."""
    split = "test" if "--test" in sys.argv else "dev"
    with QUESTIONS_PATH.open(encoding="utf-8", newline="") as file:
        questions = [row for row in csv.DictReader(file) if row["split"] == split]
    passages = load_passages()

    whole: dict[str, list[str]] = defaultdict(list)
    for p in passages:
        whole[p.source].append(f"{p.heading} {p.text}")
    first = {p.source: p for p in reversed(passages)}
    documents = [first[source] for source in whole]

    print(f"{split}: {len(questions)} questions")
    final = load_search()
    runs: list[tuple[str, KeywordIndex | None, list[Passage]]] = [
        (n, KeywordIndex(map(f, passages)), passages) for n, f in VERSIONS.items()
    ]
    runs.append(("whole document", KeywordIndex(" ".join(t) for t in whole.values()), documents))
    runs.append(("src: with number lookup", None, []))
    for name, index, items in runs:
        ranks = {}
        for row in questions:
            if index is None:
                order = [hit.source for hit in final.search(row["question"], limit=1000).hits]
            else:
                order = ranking(index.scores(row["question"]), items)
            right = set(row["relevant"].split(";"))
            ranks[row["id"]] = next((i for i, s in enumerate(order, 1) if s in right), 999)
        total = len(ranks)
        hits = {k: sum(rank <= k for rank in ranks.values()) for k in (1, 3, 5)}
        mrr = sum(1 / rank for rank in ranks.values() if rank <= 10) / total
        low, high = wilson_interval(hits[5], total)
        print(
            f"  {name:24} hit@1 {hits[1]}/{total}  hit@3 {hits[3]}/{total}  hit@5 {hits[5]}/{total}"
            f" ({low:.0%} to {high:.0%})  MRR {mrr:.2f}"
        )
        late = {key: rank for key, rank in ranks.items() if rank > 3}
        print(f"  {'':24} not in the first 3: {late}")


if __name__ == "__main__":
    main()
