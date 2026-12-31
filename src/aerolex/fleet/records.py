"""The maintenance facts AeroLex needs about one aircraft.

WHAT: One schema for the demo fleet and for a real airline.
WHY:  Only the data source should change when real records replace the demo ones.
HOW:  Every fact is a `Sourced` value. None means "the source has no value", which
      must lead to "unknown", never to "not applicable". Parts carry dates, because
      they move between aircraft.
MATH: a part is on the aircraft on a day if installed_on <= day < removed_on
DOCS: https://docs.pydantic.dev/latest/concepts/validators/
"""

import re
from collections import defaultdict
from collections.abc import Iterator
from datetime import date
from itertools import pairwise
from typing import Any, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aerolex.provenance import Provenance, Sourced

DEMO_ID = re.compile(r"DEMO-\d{3}")


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class InstalledPart(_Record):
    """One part in one place on the aircraft, with the dates it was there."""

    position: str = Field(min_length=1)
    part_number: str | None
    serial_number: str | None
    installed_on: date
    removed_on: date | None = None  # None means it is still installed

    @model_validator(mode="after")
    def _dates_in_order(self) -> Self:
        if self.removed_on and self.removed_on < self.installed_on:
            raise ValueError(f"{self.position}: removed before it was installed")
        return self


class AdWork(_Record):
    """One entry saying that work for an AD was done."""

    ad_number: str  # as written in the record, so it may be a replaced AD
    paragraphs: tuple[str, ...]
    done_on: date
    flight_hours: int | None
    document: str | None  # the instructions that were followed


class Inspection(_Record):
    """A routine inspection."""

    name: str
    done_on: date


class Defect(_Record):
    """A fault that was reported. It is open while closed_on is None."""

    description: str
    reported_on: date
    closed_on: date | None
    ad_number: str | None  # the AD whose inspection found it


class AircraftRecord(_Record):
    """Everything AeroLex knows about one aircraft."""

    aircraft_id: str = Field(min_length=1)
    model: Sourced[str | None]
    serial_number: Sourced[str | None]
    line_number: Sourced[int | None]
    engine_model: Sourced[str | None]
    # ADs ask for the original certificate. A later one only proves "not after this date".
    original_certificate_date: Sourced[date | None]
    latest_certificate_date: Sourced[date | None]
    flight_hours: Sourced[int | None]
    flight_cycles: Sourced[int | None]
    parts: tuple[Sourced[InstalledPart], ...]
    # None: the records are not available. Empty: they are available and show no work.
    ad_work: tuple[Sourced[AdWork], ...] | None
    inspections: tuple[Sourced[Inspection], ...]
    defects: tuple[Sourced[Defect], ...]

    def facts(self) -> Iterator[Sourced[Any]]:
        """Yield every labelled value of this aircraft."""
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, Sourced):
                yield value
            elif isinstance(value, tuple):
                yield from value

    def parts_on(self, day: date) -> tuple[Sourced[InstalledPart], ...]:
        """Return the parts that were installed on the given day."""
        return tuple(
            part
            for part in self.parts
            if part.value.installed_on <= day
            and (part.value.removed_on is None or day < part.value.removed_on)
        )

    @model_validator(mode="after")
    def _synthetic_needs_a_demo_id(self) -> Self:
        synthetic = any(fact.provenance is Provenance.SYNTHETIC for fact in self.facts())
        if synthetic and not DEMO_ID.fullmatch(self.aircraft_id):
            raise ValueError(f"{self.aircraft_id} has synthetic data but no DEMO-000 style ID")
        return self

    @model_validator(mode="after")
    def _one_part_per_position(self) -> Self:
        by_position: dict[str, list[InstalledPart]] = defaultdict(list)
        for part in self.parts:
            by_position[part.value.position].append(part.value)
        for position, parts in by_position.items():
            parts.sort(key=lambda part: (part.installed_on, part.removed_on or date.max))
            for earlier, later in pairwise(parts):
                if earlier.removed_on is None or later.installed_on < earlier.removed_on:
                    raise ValueError(f"{self.aircraft_id}: two parts at once in {position}")
        return self


class FleetSource(Protocol):
    """Where aircraft records come from: our generator today, an airline system later."""

    def load(self) -> tuple[AircraftRecord, ...]:
        """Return every aircraft of the fleet."""
        ...
