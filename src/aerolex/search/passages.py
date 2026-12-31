"""Cut the ADs and the rules into passages that can be searched and quoted.

WHAT: Writes one passage per AD paragraph or rule paragraph, with its source.
WHY:  v1 cut text at any "(b)" it met, and 40% of its pieces were under 100 characters.
      A passage must be a real paragraph, or nobody can check a quote.
HOW:  Use the paragraphs found by the parsers. Only join or split whole text blocks, so
      every passage is an exact copy. If an AD was published twice, use the latest
      copy. Contact details and similar routine paragraphs are left out.
MATH: passages written = passages made; a different number stops the run
DOCS: https://www.anthropic.com/engineering/contextual-retrieval
"""

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from aerolex.ads.build import RECORDS_PATH, AdRecord
from aerolex.ads.download import load_wanted
from aerolex.ads.family import FAMILY_PATH, Answer, FamilyRecord
from aerolex.ads.listing import OUTPUT_FOLDER, write_safely
from aerolex.ads.versions import STATES_PATH, AdState, State
from aerolex.rules.parse import RULES_PATH, RuleSection

logger = logging.getLogger(__name__)

PASSAGES_PATH = Path("data/processed/search/passages.jsonl")
ROUTINE_TEXT = "Comply with this AD within the compliance times specified"
LONGEST = 2000  # characters; longer paragraphs are split between their blocks
# The same in nearly every AD, so they would only add noise. The full AD keeps them.
ROUTINE = (
    "alternative methods of compliance",
    "related information",
    "additional information",
    "material incorporated by reference",
    "paperwork reduction act",
    "no reporting requirement",
    "other faa ad provisions",
    "additional ad provisions",
    "effective date",
    "affected ads",
)


EFFECTIVE = re.compile(r"\beffective ([A-Z][a-z]+ \d{1,2}, \d{4})")


class SourceKind(StrEnum):
    """What kind of document a passage comes from."""

    AD = "AD"
    RULE = "rule"


class CopyError(ValueError):
    """Raised when the latest copy of an AD is less complete than an earlier one."""


class Passage(BaseModel):
    """An exact piece of an AD or a rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passage_id: str
    kind: SourceKind
    source: str  # AD number or rule section
    title: str
    paragraph: str  # for example "(g)", or "(a) to (c)" for joined rule paragraphs
    heading: str
    text: str = Field(min_length=1)
    about: str  # what the whole document is about; helps the search, never quoted
    url: str
    as_of: str  # the day an AD was published, or the date of the rule text
    # Only for ADs:
    effective: date | None = None  # deadlines of an AD count from this day
    document_number: str | None = None
    family: Answer | None = None
    state: State | None = None
    current_ads: tuple[str, ...] = ()


def _grouped(blocks: Iterable[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """Join (label, text) blocks up to the longest size. Return first label, last, text."""
    groups: list[list[tuple[str, str]]] = []
    size = 0
    for label, text in blocks:
        if not groups or size + len(text) > LONGEST:
            groups.append([])
            size = 0
        groups[-1].append((label, text))
        size += len(text) + 1
    return [(g[0][0], g[-1][0], "\n".join(text for _, text in g)) for g in groups]


def _first_text(record: AdRecord, *headings: str) -> str:
    assert record.ad is not None
    return " ".join(
        block
        for paragraph in record.ad.paragraphs
        if paragraph.heading.lower().startswith(headings)
        for block in paragraph.blocks
    )


def effective_date(record: AdRecord) -> date | None:
    """Return the day the AD took effect, or None if the text does not say it clearly.

    The first date is the one for all persons; a second belongs to an earlier emergency AD.
    """
    match = EFFECTIVE.search(_first_text(record, "effective date"))
    return datetime.strptime(match[1], "%B %d, %Y").date() if match else None


def ad_passages(record: AdRecord, family: Answer, state: AdState, published: date) -> list[Passage]:
    """Return the passages of one AD, without its routine paragraphs."""
    if record.ad is None:
        return []
    subject = _first_text(record, "subject")
    effective = effective_date(record)
    about = f"{subject} {_first_text(record, 'unsafe condition', 'reason')}"
    passages = []
    for order, paragraph in enumerate(record.ad.paragraphs):
        if paragraph.heading.lower().startswith(ROUTINE):
            continue
        blocks = [
            (paragraph.letter, block)
            for block in paragraph.blocks
            if block and not block.startswith(ROUTINE_TEXT)
        ]
        for part, (_, _, text) in enumerate(_grouped(blocks)):
            passages.append(
                Passage(
                    passage_id=f"{record.document_number}:{order}:{part}",
                    kind=SourceKind.AD,
                    source=record.ad.ad_number,
                    title=subject,
                    paragraph=f"({paragraph.letter})",
                    heading=paragraph.heading,
                    text=text,
                    about=about,
                    url=f"https://www.federalregister.gov/d/{record.document_number}",
                    as_of=published.isoformat(),
                    effective=effective,
                    document_number=record.document_number,
                    family=family,
                    state=state.state,
                    current_ads=state.current_ads,
                )
            )
    return passages


def rule_passages(rule: RuleSection) -> list[Passage]:
    """Return the passages of one section."""
    passages = []
    blocks = [(p.number, p.text) for p in rule.paragraphs if p.text]
    for part, (first, last, text) in enumerate(_grouped(blocks)):
        label = first if first == last else f"{first} to {last}".strip()
        passages.append(
            Passage(
                passage_id=f"{rule.section}:{part}",
                kind=SourceKind.RULE,
                source=rule.section,
                title=rule.heading,
                paragraph=label if rule.exact_numbers else "",
                heading=rule.heading,
                text=text,
                about="",
                url=rule.url,
                as_of=rule.as_of,
            )
        )
    return passages


def latest_copies(
    records: Iterable[AdRecord], published: Mapping[str, date]
) -> tuple[list[AdRecord], list[str]]:
    """Return one record per AD number, and the document numbers that were left out."""
    copies: dict[str, list[AdRecord]] = defaultdict(list)
    for record in records:
        if record.ad:
            copies[record.ad.ad_number].append(record)
    kept, left_out = [], []
    for number, group in copies.items():
        group.sort(key=lambda r: published[r.document_number])
        *older, latest = group
        letters = {p.letter for p in latest.ad.paragraphs} if latest.ad else set()
        for record in older:
            assert record.ad is not None
            if missing := {p.letter for p in record.ad.paragraphs} - letters:
                raise CopyError(f"{number}: the latest copy has no paragraph {sorted(missing)}")
            left_out.append(record.document_number)
        kept.append(latest)
    return kept, left_out


def load_passages(path: Path = PASSAGES_PATH) -> list[Passage]:
    """Read the saved passages."""
    with path.open(encoding="utf-8") as file:
        return [Passage.model_validate_json(line) for line in file]


def main() -> None:
    """Make all passages, save them, and report what was left out."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    listed = load_wanted(max(OUTPUT_FOLDER.glob("listing_*")))
    published = {document.document_number: document.publication_date for document in listed}
    with FAMILY_PATH.open(encoding="utf-8") as file:
        answers = {
            item.document_number: item.decision.answer
            for item in map(FamilyRecord.model_validate_json, file)
        }
    with STATES_PATH.open(encoding="utf-8") as file:
        states = {item.ad_number: item for item in map(AdState.model_validate_json, file)}
    with RECORDS_PATH.open(encoding="utf-8") as file:
        everything = [AdRecord.model_validate_json(line) for line in file]
    wanted = [r for r in everything if answers[r.document_number] in (Answer.YES, Answer.REVIEW)]

    unread = [record.document_number for record in wanted if record.ad is None]
    records, older = latest_copies(wanted, published)
    searchable = {record.ad.ad_number for record in records if record.ad}
    others = {
        r.ad.ad_number for r in everything if r.ad and answers[r.document_number] is Answer.NO
    }
    passages: list[Passage] = []
    outdated = []
    for record in records:
        assert record.ad is not None
        current = set(states[record.ad.ad_number].current_ads)
        # The AD that replaced it covers only other aircraft, so nothing is left for ours.
        if current and current <= others - searchable:
            outdated.append(record.ad.ad_number)
            continue
        if missing := current - searchable:
            raise ValueError(f"{record.ad.ad_number} leads to {missing}, which is not searchable")
        number = record.document_number
        passages += ad_passages(
            record, answers[number], states[record.ad.ad_number], published[number]
        )
    with RULES_PATH.open(encoding="utf-8") as file:
        for rule in map(RuleSection.model_validate_json, file):
            passages += rule_passages(rule)

    if len({p.passage_id for p in passages}) != len(passages):
        raise ValueError("two passages have the same ID")
    write_safely(PASSAGES_PATH, "".join(p.model_dump_json() + "\n" for p in passages).encode())
    if len(load_passages()) != len(passages):
        raise ValueError("the saved number of passages is wrong")

    counts = Counter(p.kind.value for p in passages)
    logger.info("Passages: %s", ", ".join(f"{kind} {n}" for kind, n in counts.items()))
    sources = Counter(p.kind.value for p in {p.source: p for p in passages}.values())
    logger.info("Sources: %s", ", ".join(f"{kind} {n}" for kind, n in sources.items()))
    short = sum(len(p.text) < 100 for p in passages)
    logger.info("Under 100 characters: %d; longest: %d", short, max(len(p.text) for p in passages))
    logger.info("Older copies of the same AD left out: %d", len(older))
    logger.info("Replaced by an AD for other aircraft, left out: %s", ", ".join(outdated))
    logger.warning("Not searchable, could not be read: %d: %s", len(unread), ", ".join(unread))


if __name__ == "__main__":
    main()
