"""Rank texts by the words they share with a question (BM25).

WHAT: A small BM25 index over any list of texts.
WHY:  Part numbers and AD numbers need exact words, which embeddings handle badly. It
      is free, needs no server, and is the baseline that paid search must beat.
HOW:  Rare words count more than common ones; repeating a word helps less each time;
      long texts get no advantage. A joined word such as "214C50-2" is indexed whole and
      in parts. Plural endings are removed.
MATH: score = sum over words of idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg))
      idf = ln(1 + (N - n + 0.5) / (n + 0.5)), k1 = 1.5, b = 0.75
DOCS: https://nlp.stanford.edu/IR-book/html/htmledition/okapi-bm25-a-non-binary-model-1.html
"""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

from aerolex.text import plain_dashes

WORD = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
PARTS = re.compile(r"[-./]")
STOP_WORDS = frozenset(
    re.findall(
        r"\w+",
        "a an and any are as at be because by can do does for from has have how i if in into is it "
        "its may must my no not of on or shall that the their there this to was what when which who "
        "will with you your",
    )
)
# People type the short form; the rules often use only the long one.
ABBREVIATIONS = {
    "ad": "airworthiness directive",
    "apu": "auxiliary power unit",
    "elt": "emergency locator transmitter",
    "ifsd": "in-flight shutdown",
    "mel": "minimum equipment list",
    "pbe": "protective breathing equipment",
    "pic": "pilot in command",
    "psu": "passenger service unit",
    "tcas": "traffic collision avoidance system",
}


def _singular(word: str) -> str:
    """Remove a plural ending, so that "bolts" finds "bolt"."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "xes", "ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def words(text: str) -> list[str]:
    """Return the searchable words of a text."""
    found = []
    for word in WORD.findall(plain_dashes(text).lower()):
        parts = PARTS.split(word)
        found += [word, *parts] if len(parts) > 1 else [word]
    return [_singular(word) for word in found if word not in STOP_WORDS]


def question_words(question: str) -> list[str]:
    """Return the words of a question, with the long form of each abbreviation."""
    found = words(question)
    longer = [ABBREVIATIONS[word] for word in found if word in ABBREVIATIONS]
    return list(dict.fromkeys(found + words(" ".join(longer))))


class KeywordIndex:
    """BM25 over a fixed list of texts."""

    def __init__(self, texts: Iterable[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        counts = [Counter(words(text)) for text in texts]
        self.size = len(counts)
        lengths = [count.total() for count in counts]
        average = sum(lengths) / max(self.size, 1) or 1
        self._length_factor = [k1 * (1 - b + b * length / average) for length in lengths]
        self._places: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, count in enumerate(counts):
            for word, times in count.items():
                self._places[word].append((index, times))

    def scores(self, question: str, allowed: Sequence[bool] | None = None) -> dict[int, float]:
        """Return the score of every text that shares a word with the question."""
        result: dict[int, float] = defaultdict(float)
        for word in question_words(question):
            places = self._places.get(word, [])
            idf = math.log(1 + (self.size - len(places) + 0.5) / (len(places) + 0.5))
            for index, times in places:
                if allowed is None or allowed[index]:
                    result[index] += (
                        idf * times * (self.k1 + 1) / (times + self._length_factor[index])
                    )
        return dict(result)
