"""Load aircraft from the FAA Registry, to cross-check the B-43 list.

WHAT: Finds serial number, model and engine for the tail numbers we ask for.
WHY:  B-43 is what airlines reported. A second source shows where it is wrong,
      and some ADs apply by engine, which B-43 does not give.
HOW:  Join three files inside the ZIP by code. Owner names and addresses are
      never copied, because no AD check needs them.
MATH: a dictionary join reads each file once: O(aircraft + models + engines)
DOCS: https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download
"""

import csv
import io
import logging
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from zipfile import ZipFile

from pydantic import BaseModel, ConfigDict, Field

from aerolex.provenance import Provenance, Sourced

logger = logging.getLogger(__name__)

SOURCE = "FAA Aircraft Registry"


class RegistryAircraft(BaseModel):
    """One aircraft as the FAA registered it. None means the registry has no value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tail_number: str = Field(min_length=1)
    serial_number: str = Field(min_length=1)
    model: str | None
    engine: str | None
    # The FAA calls this "Date of Airworthiness". It may not be the original certificate.
    airworthiness_date: date | None


def _read_rows(archive: ZipFile, name: str) -> Iterator[dict[str, str]]:
    """Yield the rows of one file in the ZIP without unpacking it to disk."""
    with archive.open(name) as binary:
        yield from csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))


def _names_by_code(archive: ZipFile, name: str) -> dict[str, str]:
    """Map each code to "maker model", for example "BOEING 737-8"."""
    return {
        row["CODE"].strip(): f"{row['MFR'].strip()} {row['MODEL'].strip()}"
        for row in _read_rows(archive, name)
    }


def load_registry(path: Path, tail_numbers: set[str]) -> dict[str, Sourced[RegistryAircraft]]:
    """Return the registered aircraft for the given tail numbers, keyed by tail number."""
    found: dict[str, Sourced[RegistryAircraft]] = {}
    with ZipFile(path) as archive:
        models = _names_by_code(archive, "ACFTREF.txt")
        engines = _names_by_code(archive, "ENGINE.txt")
        as_of = date(*archive.getinfo("MASTER.txt").date_time[:3])

        for row in _read_rows(archive, "MASTER.txt"):
            tail_number = "N" + row["N-NUMBER"].strip()
            if tail_number not in tail_numbers:
                continue
            airworthy_on = row["AIR WORTH DATE"].strip()
            aircraft = RegistryAircraft(
                tail_number=tail_number,
                serial_number=row["SERIAL NUMBER"].strip(),
                model=models.get(row["MFR MDL CODE"].strip()),
                engine=engines.get(row["ENG MFR MDL"].strip()),
                airworthiness_date=date.fromisoformat(airworthy_on) if airworthy_on else None,
            )
            found[tail_number] = Sourced[RegistryAircraft](
                value=aircraft, provenance=Provenance.PUBLIC, source=SOURCE, as_of=as_of
            )

    logger.info("Registry: found %d of %d tail numbers", len(found), len(tail_numbers))
    return found
