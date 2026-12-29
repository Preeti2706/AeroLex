"""Tests for the provenance labels.

WHAT: Checks that unlabelled data is rejected and that the weakest label wins.
WHY:  If this breaks, a synthetic result could be shown as a real one.
HOW:  Each test follows Arrange, Act, Assert.
DOCS: https://docs.pytest.org/en/stable/how-to/parametrize.html
"""

from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from aerolex.provenance import Provenance, ProvenanceError, Sourced, weakest_provenance


def make_sourced(**overrides: Any) -> Sourced[str]:
    """Build a valid part number record, with any field replaced."""
    fields: dict[str, Any] = {
        "value": "PN-1",
        "provenance": "synthetic",
        "source": "demo",
        "as_of": "2026-12-28",
    }
    return Sourced[str](**(fields | overrides))


def test_valid_input_is_converted_to_real_types() -> None:
    item = make_sourced()

    assert item.provenance is Provenance.SYNTHETIC
    assert item.as_of == date(2026, 12, 28)


def test_provenance_is_required() -> None:
    with pytest.raises(ValidationError) as caught:
        Sourced[str](value="PN-1", source="demo", as_of="2026-12-28")

    error = caught.value.errors()[0]
    assert error["loc"] == ("provenance",)
    assert error["type"] == "missing"


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("value", 123),
        ("provenance", "synthetc"),
        ("source", ""),
        ("as_of", "2026-13-45"),
        ("sorce", "demo"),
    ],
)
def test_bad_field_is_rejected(field: str, bad_value: object) -> None:
    with pytest.raises(ValidationError) as caught:
        make_sourced(**{field: bad_value})

    assert caught.value.errors()[0]["loc"] == (field,)


def test_label_cannot_be_changed() -> None:
    item = make_sourced()

    with pytest.raises(ValidationError):
        item.provenance = Provenance.PUBLIC


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (["operator"], "operator"),
        (["operator", "public"], "public"),
        (["public", "estimated"], "estimated"),
        (["estimated", "synthetic"], "synthetic"),
        (["synthetic", "public", "operator"], "synthetic"),
    ],
)
def test_weakest_label_wins(labels: list[str], expected: str) -> None:
    items = [make_sourced(provenance=label) for label in labels]

    assert weakest_provenance(items) is Provenance(expected)


def test_no_inputs_is_an_error() -> None:
    with pytest.raises(ProvenanceError):
        weakest_provenance([])
        