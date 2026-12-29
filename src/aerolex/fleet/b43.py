"""Load the BTS Schedule B-43 aircraft inventory.

WHAT: Turns each CSV row into a labelled aircraft record.
WHY:  Every AD check starts from this list, so a lost aircraft is a missed AD.
HOW:  Read every value as text, validate row by row, and report each rejected
      row, unknown model name and serial number conflict.
MATH: rows read = accepted + rejected
DOCS: https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=GEH
"""

import csv
import logging
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aerolex.fleet.model_names import ResolvedModel, resolve_model
from aerolex.provenance import Provenance, Sourced

logger = logging.getLogger(__name__)

# The file gives only a year, so the day is our assumption and travels with the data.
SOURCE = "BTS Schedule B-43 (AeroLex assumes data as of 31 December)"
REQUIRED_COLUMNS = {
    "YEAR",
    "CARRIER_NAME",
    "TAIL_NUMBER",
    "SERIAL_NUMBER",
    "MODEL",
    "MANUFACTURE_YEAR",
    "AIRCRAFT_STATUS",
}


class B43FormatError(ValueError):
    """Raised when the file is not a usable B-43 export."""


class B43Aircraft(BaseModel):
    """One aircraft as one airline reported it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    carrier_name: str = Field(min_length=1)
    tail_number: str | None  # None if blank; the serial number still identifies it
    serial_number: str = Field(min_length=1)
    model: ResolvedModel
    manufacture_year: int  # year of first delivery, per 14 CFR Part 241
    aircraft_status: Literal["A", "B", "O"]  # capital lease, operating lease, owned
    raw: dict[str, str]


class RejectedRow(BaseModel):
    """A row we could not use, and why."""

    line: int
    reason: str


class B43Load(BaseModel):
    """Everything that came out of one file."""

    aircraft: list[Sourced[B43Aircraft]]
    rejected: list[RejectedRow]

    def unknown_models(self) -> Counter[str]:
        """Count the reported model names that are not in our table."""
        models = (item.value.model for item in self.aircraft)
        return Counter(model.reported for model in models if model.model is None)

    def serial_conflicts(self) -> dict[str, set[str]]:
        """Return tail numbers reported with more than one serial number."""
        serials: defaultdict[str, set[str]] = defaultdict(set)
        for item in self.aircraft:
            if item.value.tail_number is not None:
                serials[item.value.tail_number].add(item.value.serial_number)
        return {tail: found for tail, found in serials.items() if len(found) > 1}


def _parse_row(row: dict[str, str]) -> Sourced[B43Aircraft]:
    """Validate one row. Raises ValueError if any value is unusable."""
    if None in row or None in row.values():
        raise ValueError("wrong number of columns")
    aircraft = B43Aircraft(
        carrier_name=row["CARRIER_NAME"].strip(),
        tail_number=row["TAIL_NUMBER"].strip().upper() or None,
        serial_number=row["SERIAL_NUMBER"].strip(),
        model=resolve_model(row["MODEL"]),
        manufacture_year=row["MANUFACTURE_YEAR"],
        aircraft_status=row["AIRCRAFT_STATUS"].strip().upper(),
        raw=row,
    )
    return Sourced[B43Aircraft](
        value=aircraft,
        provenance=Provenance.PUBLIC,
        source=SOURCE,
        as_of=date(int(row["YEAR"]), 12, 31),
    )


def load_b43(path: Path) -> B43Load:
    """Load a B-43 CSV file without dropping any row silently."""
    aircraft: list[Sourced[B43Aircraft]] = []
    rejected: list[RejectedRow] = []

    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise B43FormatError(f"{path.name} is missing columns: {sorted(missing)}")
        for row in reader:
            try:
                aircraft.append(_parse_row(row))
            except ValueError as error:
                rejected.append(RejectedRow(line=reader.line_num, reason=str(error)))

    if not aircraft:
        raise B43FormatError(f"{path.name} has no usable rows")
    logger.info("%s: %d accepted, %d rejected", path.name, len(aircraft), len(rejected))
    return B43Load(aircraft=aircraft, rejected=rejected)
