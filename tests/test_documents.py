"""PDF extraction and chunking. PDFs are built in memory. No network."""

from __future__ import annotations

import hashlib
import itertools

import pymupdf
import pytest

from research_assistant.document_processor import (
    CorruptPdfError,
    EncryptedPdfError,
    FileTooLargeError,
    TooManyPagesError,
    UnsupportedFileTypeError,
    chunk_document,
    clean_extracted_text,
    content_sha256,
    extract_document,
    safe_filename,
)
from research_assistant.models import ChunkStrategy, Document, Page

_MB = 1024 * 1024


def build_pdf(pages: list[str]) -> bytes:
    """Create a small PDF. An empty string is a page with no text."""
    pdf = pymupdf.open()
    try:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text, fontsize=11)
        return pdf.tobytes()
    finally:
        pdf.close()


def encrypted_pdf() -> bytes:
    pdf = pymupdf.open()
    try:
        pdf.new_page().insert_text((72, 72), "hidden text")
        return pdf.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-test",
            user_pw="user-test",
        )
    finally:
        pdf.close()


def test_multi_page_pdf_keeps_one_based_page_numbers() -> None:
    data = build_pdf(
        [
            "Alpha finding on the first page.",
            "Beta finding on the second page.",
        ]
    )
    document = extract_document(data, "paper.pdf", max_bytes=2 * _MB, max_pages=10)
    assert document.page_count == 2
    assert document.pages[0].page_number == 1
    assert "Alpha finding" in document.pages[0].text
    assert document.pages[1].page_number == 2
    assert "Beta finding" in document.pages[1].text
    assert document.warnings == []
    assert document.doc_id == content_sha256(data)


def test_blank_page_does_not_renumber_the_following_page() -> None:
    data = build_pdf(
        [
            "Alpha finding on the first page.",
            "",
            "Omega finding on the third page.",
        ]
    )
    document = extract_document(data, "with-blank.pdf", max_bytes=2 * _MB, max_pages=10)
    assert document.page_count == 3
    assert document.pages[1].text == ""
    assert document.pages[2].page_number == 3
    assert "Omega finding" in document.pages[2].text
    assert document.warnings == ["No extractable text on page 2."]
    chunks = chunk_document(
        document,
        chunk_size=800,
        chunk_overlap=100,
        strategy=ChunkStrategy.RECURSIVE,
    )
    assert [chunk.page_number for chunk in chunks] == [1, 3]
    assert all("Alpha" not in chunk.text or chunk.page_number == 1 for chunk in chunks)
    assert "Omega finding" in chunks[1].text


def test_pdf_with_no_text_warns_and_does_not_crash() -> None:
    data = build_pdf(["", ""])
    document = extract_document(data, "scan.pdf", max_bytes=2 * _MB, max_pages=10)
    assert document.page_count == 2
    assert document.warnings == [
        "This PDF has no extractable text. It may be a scan. This phase does not run OCR."
    ]
    chunks = chunk_document(
        document,
        chunk_size=200,
        chunk_overlap=20,
        strategy=ChunkStrategy.FIXED,
    )
    assert chunks == []


def test_non_pdf_bytes_are_rejected_even_with_a_pdf_name() -> None:
    with pytest.raises(UnsupportedFileTypeError, match="%PDF"):
        extract_document(b"hello this is not a pdf", "notes.pdf", max_bytes=2 * _MB, max_pages=10)


def test_empty_file_is_rejected() -> None:
    with pytest.raises(UnsupportedFileTypeError, match="empty"):
        extract_document(b"", "empty.pdf", max_bytes=2 * _MB, max_pages=10)


def test_oversize_file_is_rejected_before_it_is_parsed() -> None:
    payload = b"%PDF-1.7\n" + b"not-a-real-body" * 20
    with pytest.raises(FileTooLargeError, match="over the limit"):
        extract_document(payload, "huge.pdf", max_bytes=32, max_pages=10)


def test_corrupt_pdf_raises_a_clear_error() -> None:
    with pytest.raises(CorruptPdfError, match="could not be read"):
        extract_document(
            b"%PDF-1.7\nthis is not a pdf body",
            "broken.pdf",
            max_bytes=_MB,
            max_pages=10,
        )


def test_encrypted_pdf_is_rejected() -> None:
    with pytest.raises(EncryptedPdfError, match="encrypted"):
        extract_document(encrypted_pdf(), "secret.pdf", max_bytes=2 * _MB, max_pages=10)


def test_too_many_pages_is_rejected() -> None:
    data = build_pdf(["one", "two", "three"])
    with pytest.raises(TooManyPagesError, match="3 pages"):
        extract_document(data, "long.pdf", max_bytes=2 * _MB, max_pages=2)


def test_same_bytes_share_a_document_id_even_if_the_filename_differs() -> None:
    data = build_pdf(["Same bytes."])
    first = extract_document(data, "a.pdf", max_bytes=2 * _MB, max_pages=10)
    second = extract_document(data, "b.pdf", max_bytes=2 * _MB, max_pages=10)
    assert first.doc_id == second.doc_id
    assert first.filename == "a.pdf"
    assert second.filename == "b.pdf"
    other = extract_document(
        build_pdf(["Different bytes."]),
        "a.pdf",
        max_bytes=2 * _MB,
        max_pages=10,
    )
    assert other.doc_id != first.doc_id


def test_filename_cannot_carry_a_path() -> None:
    data = build_pdf(["Path test."])
    document = extract_document(data, "../../secret.pdf", max_bytes=2 * _MB, max_pages=10)
    assert document.filename == "secret.pdf"
    windows = extract_document(data, r"C:\Users\me\paper.pdf", max_bytes=2 * _MB, max_pages=10)
    assert windows.filename == "paper.pdf"
    assert safe_filename("   ") == "document.pdf"


def test_cleaning_joins_syllables_and_keeps_compound_hyphens() -> None:
    joined = clean_extracted_text("The informa-\ntion   was   useful.")
    assert joined == "The information was useful."
    compound = clean_extracted_text("A well-\nknown result.")
    assert compound == "A well-known result."
    untouched = clean_extracted_text("COVID-\n19 changed the study.")
    assert "COVID-" in untouched
    assert "19" in untouched
    assert "COVID19" not in untouched


def test_fixed_chunks_overlap_by_the_requested_number_of_characters() -> None:
    text = "abcdefghijklmnopqrstuvwxyz0123456789"
    document = Document(
        doc_id=hashlib.sha256(b"fixed").hexdigest(),
        filename="letters.pdf",
        page_count=1,
        pages=[Page(page_number=1, text=text)],
    )
    chunks = chunk_document(
        document,
        chunk_size=10,
        chunk_overlap=3,
        strategy=ChunkStrategy.FIXED,
    )
    assert [chunk.text for chunk in chunks] == [
        "abcdefghij",
        "hijklmnopq",
        "opqrstuvwx",
        "vwxyz01234",
        "23456789",
    ]
    for earlier, later in itertools.pairwise(chunks):
        assert earlier.text[-3:] == later.text[:3]
        assert len(earlier.text) <= 10
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3, 4]
    assert {chunk.page_number for chunk in chunks} == {1}
    assert {chunk.strategy for chunk in chunks} == {ChunkStrategy.FIXED}


def test_recursive_chunks_stay_on_one_page_and_have_stable_ids() -> None:
    sentence = "Retrieval keeps a sentence together when the window allows it. "
    text = sentence * 6
    document = Document(
        doc_id=hashlib.sha256(b"recursive").hexdigest(),
        filename="notes.pdf",
        page_count=1,
        pages=[Page(page_number=1, text=text.strip())],
    )
    kwargs = {
        "chunk_size": 80,
        "chunk_overlap": 20,
        "strategy": ChunkStrategy.RECURSIVE,
    }
    first = chunk_document(document, **kwargs)
    second = chunk_document(document, **kwargs)
    assert len(first) >= 2
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert len({chunk.chunk_id for chunk in first}) == len(first)
    assert all(chunk.page_number == 1 for chunk in first)
    assert all(len(chunk.text) <= 80 for chunk in first)
    assert [chunk.chunk_index for chunk in first] == list(range(len(first)))
    # Neighbouring chunks share a tail, snapped to a word rather than a raw count.
    overlap = 0
    earlier, later = first[0].text, first[1].text
    for size in range(1, min(len(earlier), len(later)) + 1):
        if earlier[-size:] == later[:size]:
            overlap = size
    assert overlap > 0


def test_chunks_from_different_pages_do_not_share_text() -> None:
    document = Document(
        doc_id=hashlib.sha256(b"pages").hexdigest(),
        filename="two.pdf",
        page_count=2,
        pages=[
            Page(page_number=1, text="Only on page one. " * 20),
            Page(page_number=2, text="Only on page two. " * 20),
        ],
    )
    chunks = chunk_document(
        document,
        chunk_size=40,
        chunk_overlap=10,
        strategy=ChunkStrategy.FIXED,
    )
    page_one = [chunk.text for chunk in chunks if chunk.page_number == 1]
    page_two = [chunk.text for chunk in chunks if chunk.page_number == 2]
    assert page_one and page_two
    assert all("page two" not in text for text in page_one)
    assert all("page one" not in text for text in page_two)
    assert chunks[0].doc_id == document.doc_id
    assert chunks[0].filename == "two.pdf"


def test_chunk_metadata_uses_the_document_id_and_strategy() -> None:
    data = build_pdf(["Short note."])
    document = extract_document(data, "note.pdf", max_bytes=_MB, max_pages=5)
    chunks = chunk_document(
        document,
        chunk_size=800,
        chunk_overlap=50,
        strategy=ChunkStrategy.RECURSIVE,
    )
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.doc_id == document.doc_id
    assert chunk.filename == "note.pdf"
    assert chunk.page_number == 1
    assert chunk.chunk_index == 0
    assert chunk.strategy is ChunkStrategy.RECURSIVE
    assert len(chunk.chunk_id) == 64


def test_hyphenation_survives_real_pdf_extraction() -> None:
    data = build_pdf(["The informa-\ntion was useful."])
    document = extract_document(data, "hyphen.pdf", max_bytes=_MB, max_pages=5)
    assert document.pages[0].text == "The information was useful."
