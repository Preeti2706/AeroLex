"""Correct AD numbers that the FAA itself says were misprinted.

WHAT: A written table of misprinted AD numbers, each with the FAA document that corrects it.
WHY:  With a wrong number, two different ADs look like one, and links between ADs
      reach the wrong place.
HOW:  Every row needs a source and its exact words. The code checks that the source
      really contains those words, so nobody can add a row from memory.
MATH: rows used = rows whose quote was found in the source document
DOCS: https://docs.pydantic.dev/latest/concepts/models/
"""

from pathlib import Path
from xml.etree import ElementTree

from pydantic import BaseModel, ConfigDict

from aerolex.ads.parse import ParsedAd


class CorrectionError(ValueError):
    """Raised when a row of the table does not match the documents."""


class NumberCorrection(BaseModel):
    """One misprinted AD number and the proof for the correct one."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_number: str  # the document with the misprint
    printed: str
    correct: str
    source_document: str  # the FAA document that admits the error
    quote: str


CORRECTIONS = {
    row.document_number: row
    for row in (
        NumberCorrection(
            document_number="2017-06098",
            printed="2017-07-05",
            correct="2017-07-03",
            source_document="2017-07442",
            quote="the correct number is AD 2017-07-03.",
        ),
        NumberCorrection(
            document_number="2020-13407",
            printed="2020-12-10",
            correct="2020-14-02",
            source_document="2020-13982",
            quote="The correct AD number for this AD is AD 2020-14-02",
        ),
        NumberCorrection(
            document_number="2021-18702",
            printed="2017-17-03",
            correct="2021-17-03",
            source_document="2021-19245",
            quote="The correct AD number for this AD is 2021-17-03.",
        ),
        NumberCorrection(
            document_number="2022-00993",
            printed="2021-21-23",
            correct="2021-26-23",
            source_document="2022-02881",
            quote="The correct AD number is 2021-26-23.",
        ),
        NumberCorrection(
            document_number="2024-15827",
            printed="2023-12-09",
            correct="2024-12-09",
            source_document="2024-17338",
            quote="The correct AD number is \u201cAD 2024-12-09.\u201d",
        ),
    )
}


def check_sources(corrections: dict[str, NumberCorrection], folder: Path) -> None:
    """Raise CorrectionError if a quote does not prove its correction."""
    for row in corrections.values():
        root = ElementTree.parse(folder / f"{row.source_document}.xml").getroot()
        text = " ".join("".join(root.itertext()).split())
        if row.quote not in text:
            raise CorrectionError(f"{row.source_document} does not say: {row.quote}")
        if row.correct not in row.quote:
            raise CorrectionError(f"the quote does not contain AD {row.correct}")


def correct_number(
    ad: ParsedAd, corrections: dict[str, NumberCorrection]
) -> tuple[ParsedAd, str | None]:
    """Return the AD with its correct number, and a note if it was changed."""
    row = corrections.get(ad.document_number)
    if row is None:
        return ad, None
    if ad.ad_number != row.printed:
        raise CorrectionError(f"{row.document_number} shows {ad.ad_number}, not {row.printed}")
    note = f"AD number corrected from {row.printed} to {row.correct}, see {row.source_document}"
    return ad.model_copy(update={"ad_number": row.correct}), note
