"""Tests for marking ADs as accepted, flagged or refused.

WHAT: Checks each problem on its own, and that no document disappears.
WHY:  A wrong AD marked "accepted" would be quoted as if it were correct.
HOW:  Save small made-up documents in a temporary folder and build their records.
DOCS: https://docs.pytest.org/en/stable/how-to/tmp_path.html
"""

from pathlib import Path

import pytest

from aerolex.ads.build import AdRecord, Status, build_record, flag_shared_numbers

BODY = "<HD>(a) Effective Date</HD><P>Today.</P><HD>(b) Applicability</HD><P>Model DEMO-1.</P>"


def make_record(
    folder: Path,
    document_number: str = "2026-1",
    title: str = "2026-01-02",
    header: str = "AD 2026-01-02",
    body: str = BODY,
) -> AdRecord:
    """Save one made-up document and build its record."""
    path = folder / f"{document_number}.xml"
    path.write_text(
        f"<RULE><DEPDOC>[Docket No. DEMO; {header}]</DEPDOC>"
        f"<ACT><HD>ACTION:</HD><P>Final rule.</P></ACT><FP>{title} Demo</FP>{body}</RULE>",
        encoding="utf-8",
    )
    return build_record(path)


def test_clean_document_is_accepted(tmp_path: Path) -> None:
    record = make_record(tmp_path)

    assert record.status is Status.ACCEPTED
    assert record.problems == ()
    assert record.action == "Final rule."


@pytest.mark.parametrize(
    ("title", "header", "expected"),
    [
        ("2026-01-02", "AD 2026\u201301\u201302", Status.ACCEPTED),
        ("2026-01-02R1", "2026-01-02 R1", Status.ACCEPTED),
        ("2026-01-02", "AD 2026-02-02", Status.FLAGGED),
        ("2026-01-02", "AD 2026-01-02 R1", Status.FLAGGED),
        ("2026-01-02", "", Status.FLAGGED),
    ],
)
def test_title_is_checked_against_the_header(
    tmp_path: Path, title: str, header: str, expected: Status
) -> None:
    assert make_record(tmp_path, title=title, header=header).status is expected


def test_irregular_letters_are_flagged(tmp_path: Path) -> None:
    record = make_record(tmp_path, body=BODY + "<HD>(d) Subject</HD><P>Code 27.</P>")

    assert record.status is Status.FLAGGED
    assert record.problems == ("paragraph letters are skipped or repeated",)


def test_document_that_cannot_be_parsed_is_refused_with_a_reason(tmp_path: Path) -> None:
    record = make_record(tmp_path, body="<P>Older format.</P>")

    assert record.status is Status.REFUSED
    assert record.problems == ("no paragraph (a)",)


def test_plain_text_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "00-1.txt"
    path.write_text("Older AD", encoding="utf-8")

    assert build_record(path).status is Status.REFUSED


@pytest.mark.parametrize("name", ["2026-9.xml", "00-9.txt"])
def test_missing_file_stops_the_run(tmp_path: Path, name: str) -> None:
    with pytest.raises(FileNotFoundError):
        build_record(tmp_path / name)


def test_shared_number_flags_every_copy_and_keeps_all_records(tmp_path: Path) -> None:
    records = [
        make_record(tmp_path, "2026-1"),
        make_record(tmp_path, "2026-2"),
        make_record(tmp_path, "2026-3", title="2026-01-03", header="AD 2026-01-03"),
        make_record(tmp_path, "2026-4", body="<P>Older format.</P>"),
    ]

    result = flag_shared_numbers(records)

    assert [record.document_number for record in result] == ["2026-1", "2026-2", "2026-3", "2026-4"]
    assert result[0].problems == ("same AD number in 2026-2",)
    assert result[1].problems == ("same AD number in 2026-1",)
    assert result[2].status is Status.ACCEPTED
    assert result[3].status is Status.REFUSED


def test_saved_record_can_be_loaded_again(tmp_path: Path) -> None:
    record = make_record(tmp_path)

    assert AdRecord.model_validate_json(record.model_dump_json()) == record
