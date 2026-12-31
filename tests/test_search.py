"""Tests for passages, keyword ranking and search. They need no downloaded data."""

import csv
from datetime import date
from pathlib import Path

import pytest

from aerolex.ads.build import AdRecord
from aerolex.ads.family import COVERAGE_NOTE, Answer, FamilyDecision
from aerolex.ads.parse import AdParagraph, ParsedAd
from aerolex.ads.versions import AdState, State
from aerolex.rules.parse import RuleParagraph, RuleSection
from aerolex.search.keywords import KeywordIndex, question_words, words
from aerolex.search.passages import (
    LONGEST,
    CopyError,
    Passage,
    SourceKind,
    ad_passages,
    latest_copies,
    rule_passages,
)
from aerolex.search.search import KeywordSearch


def ad_record(
    number: str = "2024-01-01", document: str = "2024-00001", **paragraphs: tuple[str, ...]
) -> AdRecord:
    """Return an AD. Keys are headings with "_" for spaces."""
    items = tuple(
        AdParagraph(letter="abcdefghij"[i], heading=name.replace("_", " "), blocks=blocks)
        for i, (name, blocks) in enumerate(paragraphs.items())
    )
    ad = ParsedAd(
        document_number=document,
        ad_number=number,
        title_line="",
        paragraphs=items,
        irregular_letters=False,
    )
    return AdRecord(document_number=document, header="", action="", ad=ad, problems=())


def state(
    number: str, kind: State = State.LATEST, current: tuple[str, ...] | None = None
) -> AdState:
    return AdState(
        ad_number=number,
        state=kind,
        current_ads=(number,) if current is None else current,
        links=(),
    )


def make_ad(record: AdRecord, ad_state: AdState | None = None) -> list[Passage]:
    assert record.ad is not None
    return ad_passages(record, Answer.YES, ad_state or state(record.ad.ad_number), date(2024, 1, 1))


def make_rule(section: str, *texts: str, exact: bool = True) -> list[Passage]:
    paragraphs = tuple(
        RuleParagraph(number=f"({'abcdefgh'[i]})", text=text) for i, text in enumerate(texts)
    )
    return rule_passages(
        RuleSection(
            part=section.split(".")[0],
            section=section,
            heading=f"§ {section}",
            as_of="2026-12-28",
            url="https://www.ecfr.gov/",
            paragraphs=paragraphs,
            pending_amendments=(),
            exact_numbers=exact,
        )
    )


# --- Words and ranking ---


def test_words() -> None:
    assert words("The Bolts of 737\u20138") == ["bolt", "737-8", "737", "8"]
    assert words("assemblies, boxes, pass, status") == ["assembly", "box", "pass", "status"]


def test_abbreviations_are_added_not_replaced() -> None:
    assert question_words("APU leak") == ["apu", "leak", "auxiliary", "power", "unit"]


def test_bm25_score_matches_the_formula() -> None:
    # N=2, n=1: idf = ln(1 + 1.5/1.5) = ln 2. Equal lengths and tf=1: the rest is 2.5/2.5 = 1.
    scores = KeywordIndex(["bolt loose", "door crack"]).scores("bolt")
    assert scores == {0: pytest.approx(0.693147, abs=1e-6)}


def test_rare_words_count_more_and_unknown_words_find_nothing() -> None:
    index = KeywordIndex(["airplane bolt", "airplane door", "airplane seat"])
    scores = index.scores("airplane bolt")
    assert max(scores, key=lambda i: scores[i]) == 0
    assert index.scores("helicopter") == {}
    assert KeywordIndex([]).scores("bolt") == {}


# --- Passages ---


def test_ad_passages_are_exact_and_routine_text_is_left_out() -> None:
    record = ad_record(
        Subject=("Code 27, Flight controls.",),
        Unsafe_Condition=("A bolt was loose.",),
        Compliance=("Comply with this AD within the compliance times specified, unless done.",),
        Inspection=("Within 30 days, inspect.", "Note 1: see the message."),
        Related_Information=("Contact a person.",),
    )
    passages = make_ad(record)
    assert [p.heading for p in passages] == ["Subject", "Unsafe Condition", "Inspection"]
    assert passages[2].text == "Within 30 days, inspect.\nNote 1: see the message."
    assert passages[2].paragraph == "(d)"
    assert "A bolt was loose." in passages[2].about


def test_long_text_is_split_only_between_blocks_and_nothing_is_lost() -> None:
    blocks = tuple(f"({i}) " + "x" * 700 for i in range(7))
    passages = make_ad(ad_record(Required_Actions=blocks))
    assert len(passages) > 1
    assert all(len(p.text) <= LONGEST for p in passages)
    assert tuple("\n".join(p.text for p in passages).split("\n")) == blocks
    assert len({p.passage_id for p in passages}) == len(passages)


def test_rule_passages_name_their_paragraphs() -> None:
    assert [p.paragraph for p in make_rule("91.7", "One.", "Two.")] == ["(a) to (b)"]
    assert [p.paragraph for p in make_rule("91.7", "One.", exact=False)] == [""]
    long = make_rule("91.7", "x" * 1500, "y" * 1500)
    assert [p.paragraph for p in long] == ["(a)", "(b)"]


def test_latest_copy_of_an_ad_is_used() -> None:
    old = ad_record(document="old", Inspection=("Within 30 days.",))
    new = ad_record(document="new", Inspection=("Within 60 days.",))
    published = {"old": date(2024, 1, 1), "new": date(2024, 2, 1)}
    kept, left_out = latest_copies([new, old], published)
    assert [r.document_number for r in kept] == ["new"]
    assert left_out == ["old"]


def test_shorter_correction_stops_the_run() -> None:
    old = ad_record(document="old", Subject=("Bolts.",), Inspection=("Within 30 days.",))
    new = ad_record(document="new", Subject=("Bolts.",))
    with pytest.raises(CopyError, match="no paragraph"):
        latest_copies([old, new], {"old": date(2024, 1, 1), "new": date(2024, 2, 1)})


# --- Search ---

OLD, NEW, BOLT, GONE = "2020-01-01", "2022-02-02", "2024-03-04", "2019-09-09"
STATES = {
    OLD: state(OLD, State.REPLACED, (NEW,)),
    NEW: state(NEW),
    BOLT: state(BOLT),
    GONE: state(GONE, State.REMOVED, ()),
    "2023-05-05": state("2023-05-05"),
    "2018-08-08": state("2018-08-08", State.REPLACED, ("2023-05-05",)),
}
OTHER = FamilyDecision(answer=Answer.NO, reason="names only other products", quote="")


@pytest.fixture
def search() -> KeywordSearch:
    passages = [
        *make_ad(ad_record(OLD, "d1", Action=("Test the cabin horn weekly.",)), STATES[OLD]),
        *make_ad(ad_record(NEW, "d2", Action=("Test the cabin switch.",)), STATES[NEW]),
        *make_ad(ad_record(BOLT, "d3", Action=("Inspect the rudder bolts.",)), STATES[BOLT]),
        *make_ad(ad_record(GONE, "d4", Action=("Paint the propeller.",)), STATES[GONE]),
        *make_rule("91.7", "The pilot decides about the rudder."),
    ]
    return KeywordSearch(passages, STATES, {"2023-05-05": OTHER})


def test_words_find_the_right_ad(search: KeywordSearch) -> None:
    result = search.search("rudder bolt")
    assert [hit.source for hit in result.hits] == [BOLT, "91.7"]
    assert result.notices == ()


def test_kind_filter_applies_before_ranking(search: KeywordSearch) -> None:
    hits = search.search("rudder bolt", limit=1, kind=SourceKind.RULE).hits
    assert [hit.source for hit in hits] == ["91.7"]
    assert not search.search(BOLT, kind=SourceKind.RULE).hits


def test_replaced_ad_leads_to_the_current_one(search: KeywordSearch) -> None:
    for question in ("horn", OLD, f"AD {OLD}"):
        hits = search.search(question).hits
        assert [hit.source for hit in hits] == [NEW]
        assert hits[0].found_through == (OLD,)
        assert {p.source for p in hits[0].passages} == {NEW}
    assert f"replaced. Now see AD {NEW}" in search.search(OLD).notices[0]


def test_removed_ad_is_never_a_result(search: KeywordSearch) -> None:
    assert not search.search("propeller").hits
    result = search.search(GONE)
    assert not result.hits
    assert "removed" in result.notices[0]


def test_numbers_we_cannot_show_give_a_notice(search: KeywordSearch) -> None:
    assert COVERAGE_NOTE in search.search("AD 1999-01-01").notices[0]
    assert "does not concern the 737-8 family" in search.search("2023-05-05").notices[0]
    assert "does not concern the 737-8 family" in search.search("2018-08-08").notices[0]
    assert "91.999" in search.search("14 CFR 91.999").notices[0]


def test_section_number_is_looked_up(search: KeywordSearch) -> None:
    hits = search.search("section 91.7").hits
    assert [(hit.source, hit.score) for hit in hits] == [("91.7", None)]


def test_question_can_combine_a_number_and_words(search: KeywordSearch) -> None:
    hits = search.search(f"is {NEW} about rudder bolts?").hits
    assert [hit.source for hit in hits] == [NEW, BOLT, "91.7"]


def test_unrelated_question_finds_nothing(search: KeywordSearch) -> None:
    assert not search.search("pizza recipe").hits
    assert not search.search("").hits


def test_question_file_is_complete() -> None:
    path = Path("evals/datasets/search_questions.csv")
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len({row["id"] for row in rows}) == len(rows) == 44
    assert {row["split"] for row in rows} == {"dev", "test"}
    assert all(row["question"] and row["relevant"] for row in rows)
