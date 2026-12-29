"""Translate the model names airlines report into the names ADs use.

WHAT: `resolve_model` maps a reported name such as "MAX8" to "737-8".
WHY:  An exact text match misses aircraft, and a missed AD is our worst error.
HOW:  Only names in a written table are translated. A translation we chose
      carries a note that every answer using it must show. Any other name
      gives None, meaning unknown.
MATH: recall = found applicable aircraft / all applicable aircraft
DOCS: https://docs.pydantic.dev/latest/concepts/models/
"""

from pydantic import BaseModel, ConfigDict

from aerolex.text import plain_dashes


class ResolvedModel(BaseModel):
    """A reported model name and what AeroLex understands it to mean."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reported: str
    model: str | None
    assumption: str | None = None


_SAME_NAME = frozenset({"737-8", "737-8200"})

# Our own mapping. Checked on 2026-12-28: the FAA Registry lists all 123 aircraft
# reported as "MAX8" in the 2025 B-43 file as Model 737-8.
_ASSUMED = {"MAX8": "737-8"}
# Hyphen, non-breaking hyphen and en dash all become the plain "-".
_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2013": "-"})


def resolve_model(reported: str) -> ResolvedModel:
    """Return the AD model name for a reported name, or None if it is unknown."""
    name = plain_dashes(reported).strip().upper()
    if name in _SAME_NAME:
        return ResolvedModel(reported=reported, model=name)
    if name in _ASSUMED:
        model = _ASSUMED[name]
        assumption = f"AeroLex mapping: reported as '{reported}', treated as Model {model}."
        return ResolvedModel(reported=reported, model=model, assumption=assumption)
    return ResolvedModel(reported=reported, model=None)
