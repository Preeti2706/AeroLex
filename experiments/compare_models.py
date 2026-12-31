"""Compare search by words, by meaning, both together, and with a reranker.

WHAT: The same questions for every method and every Voyage model.
WHY:  Choose models by results on our questions, not by their reputation or price.
HOW:  "Both" joins two rankings with reciprocal rank fusion. A reranker reads the
      question together with the best 20 passages. Reranker answers are saved, so a second
      run costs nothing. Choose on dev. A test run needs the name of the one chosen method,
      so that the test questions cannot influence the choice. Every method becomes one
      MLflow run; dev and test are kept apart.
MATH: fusion score = sum over rankings of 1 / (60 + rank)
DOCS: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf

Run: python experiments/compare_models.py [--rerank]
     python experiments/compare_models.py --test "meaning voyage-4"
"""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from compare_search import QUESTIONS_PATH, ranking
from score_review import wilson_interval

from aerolex.config import get_settings
from aerolex.evaluation.tracking import Tracker, fingerprint
from aerolex.search.keywords import KeywordIndex
from aerolex.search.local import LOCAL_MODELS, LOCAL_RERANKER, LocalEmbedder, LocalReranker
from aerolex.search.passages import PASSAGES_PATH, load_passages
from aerolex.search.search import index_text
from aerolex.search.vectors import MissingVectorError, VectorStore, question_vectors, vector_text
from aerolex.search.voyage import Voyage, open_voyage
from aerolex.spending import PRICES

LOCAL = tuple(LOCAL_MODELS)
QWEN = "Qwen/Qwen3-Embedding-0.6B"  # its vectors come from embed_qwen.py
MODELS = (*LOCAL, QWEN, "voyage-4-lite", "voyage-4", "voyage-4-large")
RERANKERS = (LOCAL_RERANKER, "rerank-3-lite", "rerank-3")
CANDIDATES = 20
RERANK_CACHE = Path("data/processed/search/rerank_cache.jsonl")

type Scores = dict[int, float]


def fuse(rankings: Iterable[Mapping[int, float]], depth: int = 50) -> Scores:
    """Join rankings by position, because their scores are not comparable."""
    fused: Scores = defaultdict(float)
    for scores in rankings:
        for rank, index in enumerate(sorted(scores, key=lambda i: (-scores[i], i))[:depth], 1):
            fused[index] += 1 / (60 + rank)
    return dict(fused)


class CachedReranker:
    """Rerankers that are asked only once for each question."""

    def __init__(self, voyage: Voyage, texts: list[str]) -> None:
        self.voyage = voyage
        self.local = LocalReranker()
        self.texts = texts
        self.saved: dict[str, list[float]] = {}
        if RERANK_CACHE.exists():
            for line in RERANK_CACHE.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.saved[row["key"]] = row["scores"]

    def scores(self, question: str, candidates: Scores, model: str) -> Scores:
        """Score the best candidates again."""
        best = sorted(candidates, key=lambda i: (-candidates[i], i))[:CANDIDATES]
        documents = [self.texts[i] for i in best]
        key = hashlib.sha256(json.dumps([model, question, documents]).encode()).hexdigest()
        if key not in self.saved:
            reranker = self.local if model == LOCAL_RERANKER else self.voyage
            self.saved[key] = reranker.rerank(question, documents, model)
            with RERANK_CACHE.open("a", encoding="utf-8") as file:
                file.write(json.dumps({"key": key, "scores": self.saved[key]}) + "\n")
        return dict(zip(best, self.saved[key], strict=True))


def main() -> None:
    """Print one line per method."""
    split, chosen = "dev", None
    if "--test" in sys.argv:
        split = "test"
        chosen = sys.argv[-1]
        if chosen.split(" ")[0] not in {"words", "meaning", "both"}:
            sys.exit('Name the one chosen method: --test "meaning voyage-4"')
    with QUESTIONS_PATH.open(encoding="utf-8", newline="") as file:
        # Numbers are looked up directly, so they say nothing about these methods.
        rows = [r for r in csv.DictReader(file) if r["split"] == split and r["kind"] != "number"]
    questions = [row["question"] for row in rows]
    passages = load_passages()
    texts = [vector_text(passage) for passage in passages]
    index = KeywordIndex(index_text(passage) for passage in passages)
    words = [index.scores(question) for question in questions]
    methods: dict[str, list[Scores]] = {"words": words}

    settings = get_settings()
    tracker = Tracker(settings.tracking_database)
    with open_voyage(settings) as voyage:
        ledger = voyage.ledger
        before = ledger.total()
        for model in MODELS:
            if chosen and model.split("/")[-1] not in chosen.split(" "):
                continue
            store = VectorStore(model)
            try:
                matrix = store.matrix(texts)
            except MissingVectorError as error:
                print(f"SKIPPED {error}")
                continue
            if model == QWEN:
                asked = store.matrix(questions, "query")
            else:
                embedder = LocalEmbedder(model) if model in LOCAL else voyage
                asked = question_vectors(questions, store, embedder)
            found = asked @ matrix.T
            meaning = [dict(enumerate(map(float, row))) for row in found]
            short = model.split("/")[-1]
            methods[f"meaning {short}"] = meaning
            methods[f"both {short}"] = [fuse(pair) for pair in zip(words, meaning, strict=True)]
        if "--rerank" in sys.argv:
            reranker = CachedReranker(voyage, texts)
            for base in [name for name in methods if name.startswith("both ")]:
                for model in RERANKERS:
                    # Voyage rerankers only on the main model: each costs an hour of waiting.
                    if model != LOCAL_RERANKER and not base.endswith(settings.embedding_model):
                        continue
                    methods[f"{base} > {model.split('/')[-1]}"] = [
                        reranker.scores(question, scores, model)
                        for question, scores in zip(questions, methods[base], strict=True)
                    ]

    print(f"\n{split}: {len(rows)} questions (without the number questions)")
    first_ranks: dict[str, list[int]] = {}
    for name, results in methods.items():
        ranks = []
        for row, scores in zip(rows, results, strict=True):
            right = set(row["relevant"].split(";"))
            order = ranking(scores, passages)
            ranks.append(next((i for i, s in enumerate(order, 1) if s in right), 999))
        first_ranks[name] = ranks
        if chosen and name != chosen:
            continue
        total = len(ranks)
        hits = {k: sum(rank <= k for rank in ranks) for k in (1, 3, 5)}
        mrr = sum(1 / rank for rank in ranks if rank <= 10) / total
        low, high = wilson_interval(hits[5], total)
        fixed = sum(a > 5 >= b for a, b in zip(first_ranks["words"], ranks, strict=True))
        broken = sum(a <= 5 < b for a, b in zip(first_ranks["words"], ranks, strict=True))
        late = [row["id"] for row, rank in zip(rows, ranks, strict=True) if rank > 5]
        print(
            f"{name:58} hit@1 {hits[1]:2}  hit@3 {hits[3]:2}  hit@5 {hits[5]:2} of {total}"
            f" ({low:.0%}-{high:.0%})  MRR {mrr:.2f}  against words: +{fixed} -{broken}"
            f"  not in 5: {' '.join(late)}"
        )
        parts = name.split(" ")
        tracker.record(
            f"search {split}",
            name,
            params={
                "way": parts[0],
                "embedding_model": parts[1] if len(parts) > 1 else "none",
                "reranker": parts[3] if len(parts) > 3 else "none",
                "usd_per_million_tokens": PRICES.get(parts[1], (0.0,))[0] if len(parts) > 1 else 0,
                "questions_file": QUESTIONS_PATH.name,
                "questions_fingerprint": fingerprint(QUESTIONS_PATH),
                "questions": total,
                "passages_fingerprint": fingerprint(PASSAGES_PATH),
                "passages": len(passages),
            },
            metrics={
                **{f"hit_at_{k}": count / total for k, count in hits.items()},
                "hit_at_5_low": low,
                "hit_at_5_high": high,
                "mrr_at_10": mrr,
            },
            # 999 means that no right answer was found.
            details={"ranks": {row["id"]: r for row, r in zip(rows, ranks, strict=True)}},
        )
    print(f"Saved in {settings.tracking_database}")
    print(f"Cost of this run: ${ledger.total() - before:.4f}")


if __name__ == "__main__":
    main()
