"""Tests for the B-43 and FAA Registry comparison.

WHAT: Checks all three results and what each conflict message says.
WHY:  A hidden conflict sends the wrong aircraft into an AD check.
HOW:  Build one record per source, change one field, compare.
DOCS: https://docs.pytest.org/en/stable/how-to/parametrize.html
"""

from datetime import date

import pytest

from aerolex.fleet.b43 import B43Aircraft
from aerolex.fleet.crosscheck import CheckedAircraft, CheckStatus, check_aircraft
from aerolex.fleet.model_names import resolve_model
from aerolex.fleet.registry import RegistryAircraft
from aerolex.provenance import Sourced


def check(
    b43_serial: str = "1001",
    b43_model: str = "737-8",
    registry_serial: str = "1001",
    registry_model: str | None = "BOEING 737-8",
    tail: str | None = "DEMO-001",
) -> CheckedAircraft:
    """Compare one made-up aircraft with a registry that holds only DEMO-001."""
    reported = B43Aircraft(
        carrier_name="Demo Air",
        tail_number=tail,
        serial_number=b43_serial,
        model=resolve_model(b43_model),
        manufacture_year=2020,
        aircraft_status="O",
        raw={},
    )
    registered = RegistryAircraft(
        tail_number="DEMO-001",
        serial_number=registry_serial,
        model=registry_model,
        engine=None,
        airworthiness_date=None,
    )
    label = {"provenance": "synthetic", "source": "test", "as_of": date(2026, 12, 29)}
    return check_aircraft(
        Sourced[B43Aircraft](value=reported, **label),
        {"DEMO-001": Sourced[RegistryAircraft](value=registered, **label)},
    )


@pytest.mark.parametrize(
    ("b43_serial", "registry_serial"),
    [("1001", "1001"), ("805", "0805"), ("4080022", "408-0022"), ("ab 1", "AB1")],
)
def test_same_serial_is_confirmed(b43_serial: str, registry_serial: str) -> None:
    result = check(b43_serial=b43_serial, registry_serial=registry_serial)

    assert result.status is CheckStatus.CONFIRMED
    assert result.reported.value.serial_number == b43_serial


@pytest.mark.parametrize(
    ("b43_serial", "registry_serial"), [("1744", "1741"), ("850", "85"), ("56791", "65791")]
)
def test_different_serial_is_a_conflict(b43_serial: str, registry_serial: str) -> None:
    result = check(b43_serial=b43_serial, registry_serial=registry_serial)

    assert result.status is CheckStatus.CONFLICT
    assert result.problems == (f"serial: B-43 {b43_serial}, registry {registry_serial}",)


@pytest.mark.parametrize("registry_model", ["BOEING 737-800", "BOEING 737-8200", None])
def test_different_model_is_a_conflict(registry_model: str | None) -> None:
    result = check(registry_model=registry_model)

    assert result.status is CheckStatus.CONFLICT
    assert result.problems == (f"model: B-43 737-8, registry {registry_model}",)


def test_both_problems_are_reported() -> None:
    result = check(registry_serial="9999", registry_model="BOEING 737-800")

    assert len(result.problems) == 2


def test_unknown_model_name_is_not_compared() -> None:
    result = check(b43_model="A320-232", registry_model="AIRBUS A320-232")

    assert result.status is CheckStatus.CONFIRMED


@pytest.mark.parametrize("tail", ["DEMO-999", None])
def test_aircraft_missing_from_registry_is_unchecked(tail: str | None) -> None:
    result = check(tail=tail)

    assert result.status is CheckStatus.UNCHECKED
    assert result.registered is None
    