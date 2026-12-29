"""Tests for translating reported model names into AD model names.

WHAT: Checks known names, our own mappings, unknown names and dash variants.
WHY:  A name we fail to recognise can hide an AD; a wrong guess is just as bad.
HOW:  Compare the whole result, so an unexpected note also fails the test.
DOCS: https://docs.pytest.org/en/stable/how-to/parametrize.html
"""

import pytest

from aerolex.fleet.model_names import ResolvedModel, resolve_model


@pytest.mark.parametrize("name", ["737-8", "737-8200"])
def test_official_name_is_kept_without_a_note(name: str) -> None:
    assert resolve_model(name) == ResolvedModel(reported=name, model=name)


def test_our_mapping_always_carries_a_note() -> None:
    result = resolve_model(" max8 ")

    assert result.reported == " max8 "
    assert result.model == "737-8"
    assert result.assumption is not None
    assert "AeroLex mapping" in result.assumption


@pytest.mark.parametrize("name", ["737-800", "737-80", "747-8", "MAX9", ""])
def test_unlisted_name_is_unknown(name: str) -> None:
    assert resolve_model(name) == ResolvedModel(reported=name, model=None)


@pytest.mark.parametrize("dash", ["\u2010", "\u2011", "\u2013"])
def test_other_dashes_are_read_as_a_hyphen(dash: str) -> None:
    assert resolve_model(f"737{dash}8").model == "737-8"
    