"""Find out which ADs have been replaced, removed or affected by a later AD.

WHAT: Gives each AD a state, with the later AD that caused it and the exact words.
WHY:  A replaced AD still reads like a valid one. Quoting it as current would send
      an engineer to old instructions.
HOW:  Read the "Affected ADs" paragraph of every AD and turn it into links from
      the later AD to the earlier one. Then look at the links that reach each AD.
MATH: ADs = replaced + removed + affected + no later AD found
DOCS: https://docs.python.org/3/library/re.html#re.finditer
"""

import re
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from aerolex.ads.build import RECORDS_PATH, AdRecord
from aerolex.ads.family import FAMILY_PATH, Answer, FamilyRecord
from aerolex.ads.listing import write_safely
from aerolex.text import plain_dashes

STATES_PATH = Path("data/processed/ads/states.jsonl")

# Either a verb, which sets the meaning, or an AD number, which takes the last verb.
VERB_OR_NUMBER = re.compile(
    r"\b(?:(?P<replaces>replaces|supersedes|revises)|(?P<removes>removes)"
    r"|(?P<affects>affects?|terminates?)|(?P<number>\d{2,4}-\d{2}-\d{2})(?: ?(?P<revision>R\d))?)\b"
)


class Kind(StrEnum):
    """What a later AD does to an earlier one."""

    REPLACES = "replaces"
    REMOVES = "removes"
    AFFECTS = "affects"  # changes or ends only some requirements


class State(StrEnum):
    """What we know about an AD today."""

    REPLACED = "replaced"
    REMOVED = "removed"
    AFFECTED = "affected"  # still in force, but a person must check what changed
    LATEST = "no later AD found"  # careful wording: a later AD could be missing from our data


class AdLink(BaseModel):
    """One statement in a later AD about an earlier AD."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    later_ad: str
    later_document: str
    kind: Kind
    earlier_ad: str
    quote: str


class AdState(BaseModel):
    """The state of one AD and the links that explain it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ad_number: str
    state: State
    current_ads: tuple[str, ...]  # where the chain of replacements ends
    links: tuple[AdLink, ...]


def find_links(record: AdRecord) -> list[AdLink]:
    """Return what this AD says about earlier ADs."""
    if record.ad is None:
        return []
    removal = "removal" in record.action.lower()
    kinds: dict[str, Kind] = {}
    quote = ""
    for paragraph in record.ad.paragraphs:
        if not paragraph.heading.lower().startswith("affected"):
            continue
        quote = " ".join(paragraph.blocks)
        kind = Kind.AFFECTS
        for match in VERB_OR_NUMBER.finditer(plain_dashes(quote)):
            if match["number"]:
                kinds.setdefault(match["number"] + (match["revision"] or ""), kind)
            elif match["affects"]:
                kind = Kind.AFFECTS
            else:
                kind = Kind.REMOVES if removal or match["removes"] else Kind.REPLACES
    return [
        AdLink(
            later_ad=record.ad.ad_number,
            later_document=record.document_number,
            kind=kind,
            earlier_ad=earlier,
            quote=quote,
        )
        for earlier, kind in kinds.items()
    ]


def _follow(ad_number: str, replaced_by: dict[str, set[str]], seen: frozenset[str]) -> set[str]:
    """Return the ADs at the end of the chain of replacements."""
    following = replaced_by.get(ad_number, set()) - seen
    if not following:
        return {ad_number}
    seen |= following
    return set().union(*(_follow(later, replaced_by, seen) for later in following))


def find_states(records: list[AdRecord]) -> dict[str, AdState]:
    """Return the state of every AD that was parsed."""
    reaching: dict[str, list[AdLink]] = defaultdict(list)
    replaced_by: dict[str, set[str]] = defaultdict(set)
    for record in records:
        for link in find_links(record):
            reaching[link.earlier_ad].append(link)
            if link.kind is Kind.REPLACES:
                replaced_by[link.earlier_ad].add(link.later_ad)

    states = {}
    for ad_number in dict.fromkeys(record.ad.ad_number for record in records if record.ad):
        links = reaching.get(ad_number, [])
        kinds = {link.kind for link in links}
        if Kind.REMOVES in kinds:
            state = State.REMOVED
        elif Kind.REPLACES in kinds:
            state = State.REPLACED
        else:
            state = State.AFFECTED if links else State.LATEST
        current = (
            set()
            if state is State.REMOVED
            else _follow(ad_number, replaced_by, frozenset({ad_number}))
        )
        states[ad_number] = AdState(
            ad_number=ad_number,
            state=state,
            current_ads=tuple(sorted(current)),
            links=tuple(links),
        )
    return states


def main() -> None:
    """Find all states, save them and report the ADs of the 737-8 family."""
    records = [
        AdRecord.model_validate_json(line)
        for line in RECORDS_PATH.read_text(encoding="utf-8").splitlines()
    ]
    states = find_states(records)
    lines = "".join(f"{state.model_dump_json()}\n" for state in states.values())
    write_safely(STATES_PATH, lines.encode())

    decisions = [
        FamilyRecord.model_validate_json(line)
        for line in FAMILY_PATH.read_text(encoding="utf-8").splitlines()
    ]
    family = {item.ad_number for item in decisions if item.decision.answer is Answer.YES}
    for title, numbers in (("All ADs", set(states)), ("737-8 family", family)):
        counts = Counter(states[number].state for number in numbers)
        print(f"{title}: {len(numbers)}")
        for state in State:
            print(f"  {state}: {counts[state]}")
    for number in sorted(family):
        state = states[number]
        if state.state is not State.LATEST:
            later = ", ".join(dict.fromkeys(link.later_ad for link in state.links))
            print(f"  AD {number} {state.state} by {later}; now {', '.join(state.current_ads)}")


if __name__ == "__main__":
    main()
