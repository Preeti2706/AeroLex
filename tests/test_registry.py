"""Tests for the FAA Registry loader, using a tiny made-up ZIP.

WHAT: Checks the join by code, missing codes, the date and the privacy rule.
WHY:  A wrong join gives an aircraft the wrong engine, and so the wrong ADs.
HOW:  Build a ZIP with the same three files and column names as the real one.
DOCS: https://docs.python.org/3/library/zipfile.html
"""

from datetime import date
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest

from aerolex.fleet.registry import load_registry
from aerolex.provenance import Provenance

FILES = {
    "ACFTREF.txt": "CODE,MFR,MODEL\nA1 ,BOEING    ,737-8   \nA2 ,AIRBUS ,A320-232\n",
    "ENGINE.txt": "CODE,MFR,MODEL\nE1 ,CFM INTL ,LEAP-1B28 \n",
    "MASTER.txt": (
        "N-NUMBER,SERIAL NUMBER,MFR MDL CODE,ENG MFR MDL,AIR WORTH DATE,NAME,STREET\n"
        "1AA  ,1001   ,A1 ,E1 ,20230115,PRIVATE OWNER,1 SECRET ROAD\n"
        "2BB  ,1002   ,A1 ,E9 ,        ,PRIVATE OWNER,1 SECRET ROAD\n"
        "3CC  ,1003   ,A2 ,E1 ,20240305,PRIVATE OWNER,1 SECRET ROAD\n"
    ),
}


@pytest.fixture
def registry_zip(tmp_path: Path) -> Path:
    """Write the made-up registry, dated 25 December 2026."""
    path = tmp_path / "registry.zip"
    with ZipFile(path, "w") as archive:
        for name, text in FILES.items():
            info = ZipInfo(name, date_time=(2026, 12, 25, 23, 0, 0))
            archive.writestr(info, text.encode("utf-8-sig"))
    return path


def test_codes_are_joined_to_names(registry_zip: Path) -> None:
    item = load_registry(registry_zip, {"N1AA"})["N1AA"]

    assert item.value.serial_number == "1001"
    assert item.value.model == "BOEING 737-8"
    assert item.value.engine == "CFM INTL LEAP-1B28"
    assert item.provenance is Provenance.PUBLIC
    assert item.as_of == date(2026, 12, 25)


def test_unknown_engine_code_gives_none(registry_zip: Path) -> None:
    item = load_registry(registry_zip, {"N2BB"})["N2BB"]

    assert item.value.model == "BOEING 737-8"
    assert item.value.engine is None


def test_airworthiness_date_is_read(registry_zip: Path) -> None:
    result = load_registry(registry_zip, {"N1AA", "N2BB"})

    assert result["N1AA"].value.airworthiness_date == date(2023, 1, 15)
    assert result["N2BB"].value.airworthiness_date is None


def test_only_requested_aircraft_are_returned(registry_zip: Path) -> None:
    result = load_registry(registry_zip, {"N1AA", "N3CC", "N9ZZ"})

    assert set(result) == {"N1AA", "N3CC"}


def test_owner_details_are_never_kept(registry_zip: Path) -> None:
    result = load_registry(registry_zip, {"N1AA", "N2BB", "N3CC"})

    assert "PRIVATE OWNER" not in repr(result)
    assert "SECRET ROAD" not in repr(result)
