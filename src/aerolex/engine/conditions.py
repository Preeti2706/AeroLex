"""The conditions in an AD's applicability paragraph, checked with three-way logic.

WHAT: Small checks (model, line number, certificate date, engine, part) that can be
      combined with "all of" and "any of".
WHY:  A missing fact must give "unknown". Ordinary true/false logic would turn it into
      "no", and a missed AD is the worst error AeroLex can make.
HOW:  Every check returns applicable, not applicable or unknown, with its reason and
      the facts it used. Every check carries the exact words of the AD.
MATH: Kleene logic. all of: any no -> no, else any unknown -> unknown, else yes
                    any of: any yes -> yes, else any unknown -> unknown, else no
DOCS: https://plato.stanford.edu/entries/logic-manyvalued/
"""

from collections.abc import Mapping
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from aerolex.engine.outcomes import Applies
from aerolex.fleet.records import AircraftRecord
from aerolex.provenance import Sourced

type Facts = dict[str, Sourced[Any]]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Quote(_Frozen):
    """Exact words from one paragraph of the AD."""

    paragraph: str = Field(pattern=r"^[a-z]$")
    text: str = Field(min_length=1)


class Finding(_Frozen):
    """The result of one check."""

    applies: Applies
    reasons: tuple[str, ...]
    facts: Mapping[str, Sourced[Any]]


class _Check(_Frozen):
    quote: Quote


def _finding(applies: Applies, reason: str, facts: Facts) -> Finding:
    return Finding(applies=applies, reasons=(reason,), facts=facts)


def _yes_or_no(result: bool) -> Applies:
    return Applies.YES if result else Applies.NO


class ModelIs(_Check):
    """The aircraft is one of the named models. 737-8, 737-800 and 737-8200 all differ."""

    kind: Literal["model"] = "model"
    models: tuple[str, ...]

    def check(self, aircraft: AircraftRecord, _day: date) -> Finding:
        """Compare the whole model name, never a part of it."""
        facts: Facts = {"model": aircraft.model}
        model = aircraft.model.value
        if model is None:
            return _finding(Applies.UNKNOWN, "the model is missing", facts)
        result = _yes_or_no(model in self.models)
        verb = "is" if result is Applies.YES else "is not"
        return _finding(result, f"model {model} {verb} named in the AD", facts)


class LineNumberIn(_Check):
    """The line number is in a range or a list."""

    kind: Literal["line number"] = "line number"
    ranges: tuple[tuple[int, int], ...]  # first and last are both included

    def check(self, aircraft: AircraftRecord, _day: date) -> Finding:
        """Look for the line number in every range."""
        facts: Facts = {"line number": aircraft.line_number}
        line = aircraft.line_number.value
        if line is None:
            return _finding(Applies.UNKNOWN, "the line number is missing", facts)
        result = _yes_or_no(any(first <= line <= last for first, last in self.ranges))
        verb = "is" if result is Applies.YES else "is not"
        return _finding(result, f"line number {line} {verb} in the AD", facts)


class CertificateBy(_Check):
    """The original airworthiness certificate was issued on or before a date."""

    kind: Literal["certificate date"] = "certificate date"
    last_day: date

    def check(self, aircraft: AircraftRecord, _day: date) -> Finding:
        """Use the original date. A later certificate can prove yes, but never no."""
        original = aircraft.original_certificate_date
        latest = aircraft.latest_certificate_date
        if original.value is not None:
            result = _yes_or_no(original.value <= self.last_day)
            verb = "on or before" if result is Applies.YES else "after"
            reason = f"original certificate of {original.value} is {verb} {self.last_day}"
            return _finding(result, reason, {"original certificate date": original})

        facts: Facts = {
            "original certificate date": original,
            "latest certificate date": latest,
        }
        if latest.value is None:
            return _finding(Applies.UNKNOWN, "the certificate date is missing", facts)
        if latest.value <= self.last_day:
            reason = f"a certificate of {latest.value} is known, so the original is not later"
            return _finding(Applies.YES, reason, facts)
        reason = f"the certificate of {latest.value} may not be the original one"
        return _finding(Applies.UNKNOWN, reason, facts)


class EngineIs(_Check):
    """The aircraft has one of the named engine models."""

    kind: Literal["engine"] = "engine"
    engines: tuple[str, ...]

    def check(self, aircraft: AircraftRecord, _day: date) -> Finding:
        """Compare the whole engine name."""
        facts: Facts = {"engine model": aircraft.engine_model}
        engine = aircraft.engine_model.value
        if engine is None:
            return _finding(Applies.UNKNOWN, "the engine model is missing", facts)
        result = _yes_or_no(engine in self.engines)
        verb = "is" if result is Applies.YES else "is not"
        return _finding(result, f"engine {engine} {verb} named in the AD", facts)


class PartInstalled(_Check):
    """A part with this number, and a serial number from a list, is on the aircraft."""

    kind: Literal["part"] = "part"
    position: str  # the end of the position name, without "engine 1" or a number
    part_number: str
    places: int  # how many of these an aircraft has
    serial_list: str | None  # the document with the serial numbers, if the AD needs one

    def check(self, aircraft: AircraftRecord, day: date) -> Finding:
        """Look only at the parts that are installed on the given day."""
        parts = {
            part.value.position: part
            for part in aircraft.parts_on(day)
            if self.position in part.value.position
        }
        facts: Facts = dict(parts)
        matching = [p for p in parts.values() if p.value.part_number == self.part_number]
        if matching and self.serial_list is None:
            where = matching[0].value.position
            return _finding(Applies.YES, f"{self.part_number} is installed: {where}", facts)
        if matching:
            part = matching[0].value
            reason = (
                f"{part.position} has part number {self.part_number}. Whether its serial number "
                f"{part.serial_number} is affected is listed in {self.serial_list}, which "
                "AeroLex does not have"
            )
            return _finding(Applies.UNKNOWN, reason, facts)
        unnumbered = [name for name, p in parts.items() if p.value.part_number is None]
        if unnumbered:
            reason = f"the part number is missing: {', '.join(unnumbered)}"
            return _finding(Applies.UNKNOWN, reason, facts)
        if len(parts) < self.places:
            reason = f"only {len(parts)} of {self.places} are recorded: {self.position}"
            return _finding(Applies.UNKNOWN, reason, facts)
        return _finding(Applies.NO, f"{self.part_number} is not installed", facts)


def _combine(findings: list[Finding], order: tuple[Applies, ...]) -> Finding:
    """Return the first answer in `order` that was found, with the reasons for it."""
    result = next(answer for answer in order if any(f.applies is answer for f in findings))
    facts: Facts = {}
    for finding in findings:
        facts |= finding.facts
    reasons = tuple(r for f in findings if f.applies is result for r in f.reasons)
    return Finding(applies=result, reasons=reasons, facts=facts)


class AllOf(_Frozen):
    """Every condition must be met."""

    kind: Literal["all of"] = "all of"
    conditions: tuple["Condition", ...] = Field(min_length=1)

    def check(self, aircraft: AircraftRecord, day: date) -> Finding:
        """One "no" settles it, even if other facts are missing."""
        findings = [condition.check(aircraft, day) for condition in self.conditions]
        return _combine(findings, (Applies.NO, Applies.UNKNOWN, Applies.YES))


class AnyOf(_Frozen):
    """At least one condition must be met."""

    kind: Literal["any of"] = "any of"
    conditions: tuple["Condition", ...] = Field(min_length=1)

    def check(self, aircraft: AircraftRecord, day: date) -> Finding:
        """One "yes" settles it, even if other facts are missing."""
        findings = [condition.check(aircraft, day) for condition in self.conditions]
        return _combine(findings, (Applies.YES, Applies.UNKNOWN, Applies.NO))


type Condition = Annotated[
    ModelIs | LineNumberIn | CertificateBy | EngineIs | PartInstalled | AllOf | AnyOf,
    Field(discriminator="kind"),
]
AllOf.model_rebuild()
AnyOf.model_rebuild()


def quotes_in(condition: "Condition") -> list[Quote]:
    """Return every quote used in a condition."""
    if isinstance(condition, AllOf | AnyOf):
        return [quote for item in condition.conditions for quote in quotes_in(item)]
    return [condition.quote]
