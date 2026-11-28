"""Extract text from a PDF and split each page into chunks.

The file is read from memory. Nothing is written to disk and nothing is sent
to an embedding service. Chunks stop at a page boundary so each chunk has one
page number.
"""

from __future__ import annotations

import hashlib
import logging
import re

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from research_assistant.models import Chunk, ChunkStrategy, Document, Page

logger = logging.getLogger("research_assistant.documents")

# Prefixes we do not glue together. "well-\\nknown" stays "well-known".
# A syllable break such as "informa-\\ntion" is still joined.
_KEEP_HYPHEN_PREFIXES = frozenset(
    {
        "anti",
        "co",
        "cross",
        "extra",
        "inter",
        "intra",
        "meta",
        "multi",
        "non",
        "over",
        "post",
        "pre",
        "re",
        "self",
        "semi",
        "state",
        "sub",
        "super",
        "under",
        "well",
    }
)
_PDF_MAGIC = b"%PDF"
_RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""]


class DocumentProcessingError(Exception):
    """A file cannot be used. The message is safe to show in the UI."""


class UnsupportedFileTypeError(DocumentProcessingError):
    """The bytes are not a PDF."""


class FileTooLargeError(DocumentProcessingError):
    """The file is larger than ``MAX_UPLOAD_MB``."""


class EncryptedPdfError(DocumentProcessingError):
    """The PDF needs a password. This phase does not ask for one."""


class CorruptPdfError(DocumentProcessingError):
    """PyMuPDF could not open the file."""


class TooManyPagesError(DocumentProcessingError):
    """The PDF has more pages than ``MAX_PAGES``."""


def content_sha256(data: bytes) -> str:
    """SHA-256 hex digest of the raw upload. Used as the document id."""
    return hashlib.sha256(data).hexdigest()


def safe_filename(filename: str) -> str:
    """Keep only the final path segment. The name is a label, not a path."""
    cleaned = filename.replace("\\", "/").split("/")[-1].replace("\x00", "").strip()
    return cleaned or "document.pdf"


def clean_extracted_text(text: str) -> str:
    """Normalise whitespace and join words that a PDF broke with a hyphen.

    Hyphenation is conservative. A break between two lowercase letters is
    joined (``informa-`` + ``tion``). A common compound prefix keeps its
    hyphen (``well-`` + ``known``). A capital, a digit, or an em dash is left
    alone.
    """
    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    dehyphenated = _dehyphenate(normalised)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in dehyphenated.split("\n")]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return cleaned.strip()


def extract_document(
    data: bytes,
    filename: str,
    *,
    max_bytes: int,
    max_pages: int,
) -> Document:
    """Read one PDF from ``data``.

    Size is checked before the parser runs. The type check uses the ``%PDF``
    header, not the filename. Blank pages are kept, with empty text, so the
    page numbers of the pages that follow stay accurate.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be greater than 0.")
    if max_pages <= 0:
        raise ValueError("max_pages must be greater than 0.")

    label = safe_filename(filename)
    if not data:
        raise UnsupportedFileTypeError(f"{label} is empty.")
    if len(data) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        actual_mb = len(data) / (1024 * 1024)
        raise FileTooLargeError(
            f"{label} is {actual_mb:.1f} MB, which is over the limit of {limit_mb:.0f} MB."
        )
    if not data.startswith(_PDF_MAGIC):
        raise UnsupportedFileTypeError(
            f"{label} is not a PDF. The file does not start with the %PDF marker."
        )

    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as exc:
        raise CorruptPdfError(
            f"{label} could not be read. It may be corrupt or not a real PDF."
        ) from exc

    try:
        if pdf.needs_pass:
            raise EncryptedPdfError(
                f"{label} is encrypted. Password-protected PDFs are not supported."
            )
        page_count = pdf.page_count
        if page_count > max_pages:
            raise TooManyPagesError(
                f"{label} has {page_count} pages, which is over the limit of {max_pages}."
            )
        pages = [_read_page(pdf, number) for number in range(page_count)]
    finally:
        pdf.close()

    warnings = _warnings_for(pages)
    document = Document(
        doc_id=content_sha256(data),
        filename=label,
        page_count=page_count,
        pages=pages,
        warnings=warnings,
    )
    logger.info(
        "Extracted %s pages=%s warnings=%s doc=%s",
        label,
        page_count,
        len(warnings),
        document.doc_id[:12],
    )
    return document


def chunk_document(
    document: Document,
    *,
    chunk_size: int,
    chunk_overlap: int,
    strategy: ChunkStrategy,
) -> list[Chunk]:
    """Split each non-empty page. Chunks do not cross a page boundary.

    Overlap is applied inside a page only. A sentence that starts at the
    bottom of one page and continues on the next becomes two chunks, each
    with its own page number.
    """
    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("CHUNK_OVERLAP must be 0 or greater.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE "
            f"(got overlap={chunk_overlap}, size={chunk_size})."
        )
    if not isinstance(strategy, ChunkStrategy):
        raise ValueError("strategy must be recursive or fixed.")

    chunks: list[Chunk] = []
    index = 0
    for page in document.pages:
        if not page.text:
            continue
        for piece in _split_page(page.text, chunk_size, chunk_overlap, strategy):
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(document.doc_id, page.page_number, index, strategy, piece),
                    doc_id=document.doc_id,
                    filename=document.filename,
                    page_number=page.page_number,
                    chunk_index=index,
                    text=piece,
                    strategy=strategy,
                )
            )
            index += 1
    return chunks


def _read_page(pdf: pymupdf.Document, index: int) -> Page:
    try:
        raw = pdf[index].get_text("text")
    except ValueError as exc:
        raise EncryptedPdfError(
            "This PDF is encrypted. Password-protected PDFs are not supported."
        ) from exc
    text = clean_extracted_text(raw or "")
    return Page(page_number=index + 1, text=text)


def _warnings_for(pages: list[Page]) -> list[str]:
    empty = [page.page_number for page in pages if not page.text]
    if not empty:
        return []
    if len(empty) == len(pages):
        return ["This PDF has no extractable text. It may be a scan. This phase does not run OCR."]
    listed = ", ".join(str(number) for number in empty)
    noun = "page" if len(empty) == 1 else "pages"
    return [f"No extractable text on {noun} {listed}."]


def _split_page(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    strategy: ChunkStrategy,
) -> list[str]:
    if strategy is ChunkStrategy.FIXED:
        pieces = _fixed_pieces(text, chunk_size, chunk_overlap)
    else:
        pieces = _recursive_pieces(text, chunk_size, chunk_overlap)
    return [piece.strip() for piece in pieces if piece.strip()]


def _fixed_pieces(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    step = chunk_size - chunk_overlap
    pieces: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        pieces.append(text[start : start + chunk_size])
        if start + chunk_size >= length:
            break
        start += step
    return pieces


def _recursive_pieces(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_RECURSIVE_SEPARATORS,
        length_function=len,
        keep_separator="end",
    )
    return splitter.split_text(text)


def _chunk_id(
    doc_id: str, page_number: int, chunk_index: int, strategy: ChunkStrategy, text: str
) -> str:
    payload = f"{doc_id}\n{page_number}\n{chunk_index}\n{strategy.value}\n{text}".encode()
    return hashlib.sha256(payload).hexdigest()


def _dehyphenate(text: str) -> str:
    lines = text.split("\n")
    if len(lines) < 2:
        return text
    merged = [lines[0]]
    for nxt in lines[1:]:
        joined = _join_hyphenated_line(merged[-1], nxt)
        if joined is None:
            merged.append(nxt)
        else:
            merged[-1] = joined
    return "\n".join(merged)


def _join_hyphenated_line(previous: str, following: str) -> str | None:
    """Return one line when ``previous`` ends in a hyphenated line break."""
    if not previous.endswith("-") or previous.endswith("--"):
        return None
    left = previous[:-1]
    if not left or not left[-1].isalpha() or not left[-1].islower():
        return None
    following_stripped = following.lstrip(" \t")
    if not following_stripped or not following_stripped[0].islower():
        return None
    token = _trailing_word(left)
    if token.lower() in _KEEP_HYPHEN_PREFIXES:
        return f"{left}-{following_stripped}"
    if len(token) < 3:
        return None
    return f"{left}{following_stripped}"


def _trailing_word(text: str) -> str:
    word = []
    for character in reversed(text):
        if not character.isalpha():
            break
        word.append(character)
    return "".join(reversed(word))
