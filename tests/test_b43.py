"""Tests for the B-43 loader, using small made-up files.

WHAT: Checks cleaning, labels, rejected rows, conflicts and unusable files.
WHY:  A row lost here is an aircraft that no AD check will ever see.
HOW:  Each test writes its own CSV into a temporary folder.
DOCS: https://docs.pytest.org/en/stable/how-to/tmp_path.html
"""

import csv
from datetime import date
from pathlib import Path

import pytest

from aerolex.fleet.b43 import B43FormatError, B43Load, load_b43
from aerolex.provenance import Provenance

GOOD_ROW = {
    "YEAR": "2025",
    "CARRIER_NAME": "Demo Air",
    "TAIL_NUMBER": "DEMO-001",
    "SERIAL_NUMBER": "1001",
    "MODEL": "737-8",
    "MANUFACTURE_YEAR": "2020",
    "AIRCRAFT_STATUS": "O",
}


def load(tmp_path: Path, *changes: dict[str, str]) -> B43Load:
    """Write one row per set of changes to the good row, then load the file."""
    path = tmp_path / "b43.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(GOOD_ROW))
        writer.writeheader()
        writer.writerows(GOOD_ROW | change for change in changes)
    return load_b43(path)


def test_row_is_cleaned_and_labelled(tmp_path: Path) -> None:
    result = load(tmp_path, {"TAIL_NUMBER": " demo-001 ", "AIRCRAFT_STATUS": "b"})

    item = result.aircraft[0]
    assert item.value.tail_number == "DEMO-001"
    assert item.value.aircraft_status == "B"
    assert item.value.raw["AIRCRAFT_STATUS"] == "b"
    assert item.provenance is Provenance.PUBLIC
    assert item.as_of == date(2025, 12, 31)
    assert "assumes" in item.source


def test_missing_tail_number_keeps_the_aircraft(tmp_path: Path) -> None:
    result = load(tmp_path, {"TAIL_NUMBER": " "})

    assert result.rejected == []
    assert result.aircraft[0].value.tail_number is None
    assert result.aircraft[0].value.serial_number == "1001"


@pytest.mark.parametrize(
    "change",
    [
        {"SERIAL_NUMBER": ""},
        {"MANUFACTURE_YEAR": "abc"},
        {"AIRCRAFT_STATUS": "Z"},
        {"YEAR": "20x5"},
    ],
)
def test_bad_row_is_reported_and_the_rest_is_kept(tmp_path: Path, change: dict[str, str]) -> None:
    result = load(tmp_path, {}, change, {})

    assert len(result.aircraft) == 2
    assert [row.line for row in result.rejected] == [3]


@pytest.mark.parametrize("bad_line", ["2025,Demo Air", "2025,Demo Air,D-1,1,737-8,2020,O,extra"])
def test_wrong_number_of_columns_is_rejected(tmp_path: Path, bad_line: str) -> None:
    path = tmp_path / "b43.csv"
    good_line = ",".join(GOOD_ROW.values())
    path.write_text("\n".join([",".join(GOOD_ROW), good_line, bad_line]), encoding="utf-8")

    result = load_b43(path)

    assert len(result.aircraft) == 1
    assert result.rejected[0].reason == "wrong number of columns"


def test_only_different_serials_for_one_tail_are_a_conflict(tmp_path: Path) -> None:
    result = load(
        tmp_path,
        {"TAIL_NUMBER": "DEMO-001", "SERIAL_NUMBER": "1001"},
        {"TAIL_NUMBER": "DEMO-001", "SERIAL_NUMBER": "1002"},
        {"TAIL_NUMBER": "DEMO-002", "SERIAL_NUMBER": "2001"},
        {"TAIL_NUMBER": "DEMO-002", "SERIAL_NUMBER": "2001"},
        {"TAIL_NUMBER": "", "SERIAL_NUMBER": "3001"},
        {"TAIL_NUMBER": "", "SERIAL_NUMBER": "3002"},
    )

    assert result.serial_conflicts() == {"DEMO-001": {"1001", "1002"}}


def test_unknown_model_names_are_counted(tmp_path: Path) -> None:
    result = load(tmp_path, {"MODEL": "A320-232"}, {"MODEL": "A320-232"}, {"MODEL": "MAX8"})

    assert result.unknown_models() == {"A320-232": 2}


@pytest.mark.parametrize("content", ["", "A,B\n1,2\n", ",".join(GOOD_ROW) + "\n"])
def test_unusable_file_stops_the_load(tmp_path: Path, content: str) -> None:
    path = tmp_path / "b43.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(B43FormatError):
        load_b43(path)
        