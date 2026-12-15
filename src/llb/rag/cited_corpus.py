"""Read a corpus whose documents carry physical PDF page provenance."""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from book_ocr.contracts.projection import BOOK_OCR_PARSER as PROJECTION_PARSER

from llb.core.contracts.data_prep.corpus import PdfCitations, PdfPageCitationRecord
from llb.rag.chunking.corpus import iter_docs
from llb.rag.page_metadata import citation_sidecar_path

# The citations diagnostic a book-ocr projection uses for the offset its recovered text starts at.
TEXT_START_DIAGNOSTIC: Final = "text_start"


@dataclass(frozen=True)
class CitedDocument:
    doc_id: str
    text: str
    citations: PdfCitations


def load_cited_documents(
    root: Path, *, projected: bool, max_page: int | None = None
) -> dict[str, CitedDocument]:
    """Read canonical document offsets and verify the PDF citation partition."""
    documents = {}
    for doc_id, text in iter_docs(root):
        citations = PdfCitations.model_validate_json(
            citation_sidecar_path(root, doc_id).read_bytes()
        )
        if citations.doc_id != doc_id or (citations.parser == PROJECTION_PARSER) != projected:
            raise ValueError(
                f"{doc_id}: citation document or parser does not match the corpus lane"
            )
        front = _text_start(doc_id, citations) if projected else None
        _check_pages(doc_id, len(text), citations.pages, front, max_page)
        documents[doc_id] = CitedDocument(doc_id, text, citations)
    if not documents:
        raise ValueError(f"{root}: no corpus documents")
    return documents


def _text_start(doc_id: str, citations: PdfCitations) -> int:
    """Where a projected document's recovered text begins, after its front matter.

    book-ocr 2.0.0 opens every projected document with front matter and records its length as
    `diagnostics.text_start`; a 1.0.0 projection has neither, and its text starts at 0.
    """
    start = citations.diagnostics.get(TEXT_START_DIAGNOSTIC, 0)
    if type(start) is not int or start < 0:
        raise ValueError(f"{doc_id}: invalid projected text start {start!r}")
    return start


def _check_pages(
    doc_id: str,
    text_length: int,
    pages: list[PdfPageCitationRecord],
    front: int | None,
    max_page: int | None,
) -> None:
    """Check page offsets; `front` is None for a parsed lane and the text start for a projection.

    A projection's page character spans partition the whole file, the first one holding the
    front matter, and each page's text runs from `front` (first page) or its span start to its
    span end.
    """
    cursor = 0
    for index, page in enumerate(pages):
        if not _valid_page_offsets(page, cursor, text_length, max_page):
            raise ValueError(f"{doc_id}: invalid citation for PDF page {page.page}")
        if front is not None and not _partitions(page, cursor, front if index == 0 else cursor):
            raise ValueError(f"{doc_id}: projected page citations must partition the text")
        cursor = page.text_end
    if not pages or (front is not None and cursor != text_length):
        raise ValueError(f"{doc_id}: missing PDF page text provenance")


def _partitions(page: PdfPageCitationRecord, cursor: int, text_start: int) -> bool:
    return (
        page.char_start == cursor
        and page.text_start == text_start
        and page.text_end == page.char_end
        and page.text_end - page.text_start == page.n_chars
    )


def _valid_page_offsets(
    page: PdfPageCitationRecord, cursor: int, text_length: int, max_page: int | None
) -> bool:
    return (
        page.page >= 1
        and (max_page is None or page.page <= max_page)
        and cursor <= page.text_start <= page.text_end <= text_length
        and page.char_start <= page.text_start <= page.text_end <= page.char_end
    )
