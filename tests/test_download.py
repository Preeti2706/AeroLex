"""Tests for the AD text download, using a simulated server.

WHAT: Checks which documents are chosen, how damaged text is refused, and resuming.
WHY:  A damaged or missing AD text would later produce a wrong answer.
HOW:  Each test prepares its own listing and its own server answers.
DOCS: https://www.python-httpx.org/advanced/transports/#mock-transports
"""

from datetime import date
from pathlib import Path

import httpx
import pytest

from aerolex.ads import download
from aerolex.ads.download import UnusableTextError, download_text, load_wanted
from aerolex.ads.listing import Listing, RuleDocument, save_listing

GOOD_XML = "<RULE><P>Demo text</P><FRDOC>[FR Doc. 2026-1 Filed 1-1-26]</FRDOC></RULE>"


def make_document(number: str = "2026-1", published: str = "2026-01-02") -> RuleDocument:
    """Build one listed document that has an XML link."""
    return RuleDocument(
        document_number=number,
        title="Demo",
        action=None,
        publication_date=published,
        effective_on=None,
        full_text_xml_url=f"https://example.test/{number}.xml",
        raw_text_url=None,
        pdf_url=None,
    )


def save_list(folder: Path, name: str, *documents: RuleDocument) -> None:
    """Save a listing file as step 2a would."""
    listing = Listing(filters={}, fetched_on=date(2026, 12, 29), documents=list(documents))
    save_listing(listing, folder / f"{name}.json")


def client_for(status: int, text: str) -> httpx.Client:
    """Return a client whose server always gives the same answer."""
    return httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(status, text=text))
    )


def test_only_recent_and_older_737_documents_are_wanted(tmp_path: Path) -> None:
    older = make_document("98-1", "1998-05-01")
    save_list(tmp_path, "rules_1998", older, make_document("98-2", "1998-06-01"))
    save_list(tmp_path, "rules_2026", make_document("2026-1"))
    save_list(tmp_path, "older_737", older)

    numbers = [document.document_number for document in load_wanted(tmp_path)]

    assert sorted(numbers) == ["2026-1", "98-1"]


@pytest.mark.parametrize("text", [GOOD_XML, GOOD_XML.replace("2026-1", "2026\u20131")])
def test_good_text_is_saved_unchanged(tmp_path: Path, text: str) -> None:
    download_text(client_for(200, text), make_document(), tmp_path)

    assert (tmp_path / "2026-1.xml").read_text(encoding="utf-8") == text


@pytest.mark.parametrize(
    ("status", "text"),
    [(404, "not found"), (200, "<RULE>another document</RULE>"), (200, GOOD_XML[:-10])],
)
def test_unusable_text_is_not_saved(tmp_path: Path, status: int, text: str) -> None:
    with pytest.raises(UnusableTextError):
        download_text(client_for(status, text), make_document(), tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_refusal_by_the_server_stops_the_run(tmp_path: Path) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        download_text(client_for(403, "blocked"), make_document(), tmp_path)


def test_second_run_downloads_only_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_list(
        tmp_path / "listing_2026-12-29", "rules_2026", make_document(), make_document("2026-2")
    )
    (tmp_path / "text").mkdir()
    (tmp_path / "text" / "2026-1.xml").write_text("saved earlier", encoding="utf-8")
    requested = []
    monkeypatch.setattr(download, "OUTPUT_FOLDER", tmp_path)
    monkeypatch.setattr(download, "TEXT_FOLDER", tmp_path / "text")
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        download, "download_text", lambda client, document, folder: requested.append(document)
    )

    download.main()

    assert [document.document_number for document in requested] == ["2026-2"]
