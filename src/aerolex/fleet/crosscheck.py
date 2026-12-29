"""Compare each B-43 aircraft with the FAA Registry.

WHAT: Marks every aircraft as confirmed, conflict or unchecked.
WHY:  ADs apply by model and serial number. If two official sources disagree,
      we must say so instead of choosing one.
HOW:  Match by tail number, then compare serial number and model. Differences
      in writing only, such as "805" and "0805", are not conflicts.
MATH: aircraft = confirmed + conflict + unchecked
DOCS: https://docs.python.org/3/library/enum.html#enum.StrEnum
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from aerolex.fleet.b43 import B43Aircraft
from aerolex.fleet.registry import RegistryAircraft
from aerolex.provenance import Sourced


class CheckStatus(StrEnum):
    """What the comparison showed."""

    CONFIRMED = "confirmed"  # both sources agree
    CONFLICT = "conflict"  # the sources disagree, a person must look
    UNCHECKED = "unchecked"  # the registry has no such tail number


class CheckedAircraft(BaseModel):
    """A B-43 aircraft with its registry record and the result of comparing them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reported: Sourced[B43Aircraft]
    registered: Sourced[RegistryAircraft] | None
    status: CheckStatus
    problems: tuple[str, ...] = ()


def _comparable(serial: str) -> str:
    """Remove differences in writing. For comparison only, never for storage."""
    return serial.upper().replace("-", "").replace(" ", "").lstrip("0")


def check_aircraft(
    reported: Sourced[B43Aircraft],
    registry: dict[str, Sourced[RegistryAircraft]],
) -> CheckedAircraft:
    """Compare one reported aircraft with the registry."""
    ours = reported.value
    registered = registry.get(ours.tail_number)
    if registered is None:
        return CheckedAircraft(reported=reported, registered=None, status=CheckStatus.UNCHECKED)

    theirs = registered.value
    problems = []
    if _comparable(ours.serial_number) != _comparable(theirs.serial_number):
        problems.append(f"serial: B-43 {ours.serial_number}, registry {theirs.serial_number}")
    model = ours.model.model
    if model is not None and not (theirs.model or "").endswith(f" {model}"):
        problems.append(f"model: B-43 {model}, registry {theirs.model}")

    return CheckedAircraft(
        reported=reported,
        registered=registered,
        status=CheckStatus.CONFLICT if problems else CheckStatus.CONFIRMED,
        problems=tuple(problems),
    )
