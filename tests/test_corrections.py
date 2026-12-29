"""Tests for correcting misprinted AD numbers.

WHAT: Checks that a correction needs proof, and that every change stays visible.
WHY:  This table overrules the source text, so a wrong row would create an error.
HOW:  Use a made-up correction and a made-up FAA document in a temporary folder.
DOCS: https://docs.pytest.org/en/stable/how-to/monkeypatch.html
"""

from pathlib import Path

import pytest

from aerolex.ads import build
from aerolex.ads.corrections import (
    CORRECTIONS,
    CorrectionError,
    NumberCorrection,
    check_sources,
    correct_number,
)
from aerolex.ads.parse import ParsedAd, parse_ad

ROW = NumberCorrection(
    document_number="2026-1",
    printed="2025-01-02",
    correct="2026-01-02",
    source_document="2026-5",
    quote="The correct AD number is 2026-01-02.",
)
TABLE = {"2026-1": ROW}
RULE = (
    "<RULE><DEPDOC>AD 2025-01-02</DEPDOC><FP>2025-01-02 Demo</FP>"
    "<HD>(a) Applicability</HD><P>Model DEMO-1 airplanes.</P></RULE>"
)


def make_ad(document_number: str = "2026-1", ad_number: str = "2025-01-02") -> ParsedAd:
    """Return a small AD with this document and AD number."""
    return parse_ad(document_number, RULE.replace("2025-01-02", ad_number).encode())


def test_misprinted_number_is_corrected_with_a_note() -> None:
    ad, note = correct_number(make_ad(), TABLE)

    assert ad.ad_number == "2026-01-02"
    assert ad.title_line == "2025-01-02 Demo"
    assert note == "AD number corrected from 2025-01-02 to 2026-01-02, see 2026-5"


def test_other_document_with_the_same_number_is_not_changed() -> None:
    ad = make_ad(document_number="2026-2")

    assert correct_number(ad, TABLE) == (ad, None)


def test_unexpected_printed_number_is_an_error() -> None:
    with pytest.raises(CorrectionError, match="2024-09-09"):
        correct_number(make_ad(ad_number="2024-09-09"), TABLE)


def test_quote_in_the_source_is_accepted(tmp_path: Path) -> None:
    source = "<RULE><P>The correct AD\n number is <E>2026-01-02.</E></P></RULE>"
    (tmp_path / "2026-5.xml").write_text(source, encoding="utf-8")

    check_sources(TABLE, tmp_path)


@pytest.mark.parametrize(
    ("source", "quote", "reason"),
    [
        ("The correct AD number is 2026-01-03.", ROW.quote, "does not say"),
        ("As published, the number is wrong.", "the number is wrong", "does not contain"),
    ],
)
def test_correction_without_proof_is_an_error(
    tmp_path: Path, source: str, quote: str, reason: str
) -> None:
    (tmp_path / "2026-5.xml").write_text(f"<RULE><P>{source}</P></RULE>", encoding="utf-8")
    row = ROW.model_copy(update={"quote": quote})

    with pytest.raises(CorrectionError, match=reason):
        check_sources({"2026-1": row}, tmp_path)


def test_corrected_ad_stays_flagged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build, "CORRECTIONS", TABLE)
    path = tmp_path / "2026-1.xml"
    path.write_text(RULE, encoding="utf-8")

    record = build.build_record(path)

    assert record.ad is not None
    assert record.ad.ad_number == "2026-01-02"
    assert record.status is build.Status.FLAGGED
    assert record.problems == ("AD number corrected from 2025-01-02 to 2026-01-02, see 2026-5",)


def test_real_table_changes_every_number_it_lists() -> None:
    assert all(row.printed != row.correct for row in CORRECTIONS.values())
