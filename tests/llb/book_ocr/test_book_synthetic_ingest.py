"""The synthetic book, recovered by the library, served by this project's corpus and gold gate.

The library proves its own chain up to the projection. This follows the projection into the
benchmark: ingest, chunk page metadata, a lexical hit traced back to its PDF page and ledger block,
a gold span over the disputed reading refused, and the reviewer's decision arriving as a revision
that ingests beside the document it revises.
"""

import json
from pathlib import Path

from book_ocr.recovery.publication.projection.build import project_corpus
from book_ocr.recovery.review.build import build_review_queue
from book_ocr.recovery.review.constants import ENTER_TEXT
from book_ocr.recovery.review.decide import apply_review_decision
from book_ocr.recovery.review.io import queue_path
from book_ocr.recovery.pipeline.runner import resume_run
from book_ocr.recovery.document.structure.build import build_structure
from book_ocr.contracts.markers import MARKER_PREFIX
from book_ocr.testing.synthetic_book import begin, make_registry, write_scan
from book_ocr.testing.synthetic_pages import COLUMNS, DISPUTE, DISPUTE_TEXT, LEFT_COLUMN

from llb.goldset.schema import GoldItem, SourceSpan
from llb.goldset.validate import validate_items
from llb.prep.corpus.ingest import ingest_corpus
from llb.rag.chunking.corpus import chunk_corpus
from llb.rag.page_metadata import annotate_page_metadata
from llb.rag.vector_store.lexical_index import LexicalIndex

_UNRESOLVED = f"{MARKER_PREFIX}unresolved:"
# Fixed chunks overlap by more than the planted sentence is long, so wherever the projection's
# front matter shifts it, one chunk holds the whole sentence and the lexical probe can hit it.
_CHUNK_SIZE = 180
_CHUNK_OVERLAP = 60


def _project(run: Path, corpus: Path) -> int:
    return project_corpus(run, corpus, "redistributable", language="en", slug="scan").revisions


def _ingest(corpus: Path, staged: Path) -> list[dict[str, object]]:
    ingest_corpus(corpus, staged, min_chars=1, default_language="en")
    records = chunk_corpus(staged, "fixed", _CHUNK_SIZE, _CHUNK_OVERLAP)
    annotate_page_metadata(records, staged)
    assert records and all(record["metadata"].get("pages") for record in records)
    return records


def _hit_traces_to_its_page_and_block(records: list[dict[str, object]], staged: Path) -> None:
    index = LexicalIndex.build([str(record["text"]) for record in records])
    [(ordinal, _score)] = index.search("constraint", k=1)
    hit = records[ordinal]
    metadata = hit["metadata"]
    assert isinstance(metadata, dict) and metadata["source_pdf"] == "scan.pdf"
    assert COLUMNS in metadata["pages"]
    doc = staged / str(hit["doc_id"])
    citations = json.loads(doc.with_suffix(".citations.json").read_bytes())
    page = next(item for item in citations["pages"] if item["page"] == COLUMNS)
    text = doc.read_text(encoding="utf-8")
    blocks = [
        item
        for item in page["blocks"]
        if LEFT_COLUMN in text[item["char_start"] : item["char_end"]]
    ]
    assert blocks and blocks[0]["block_id"].startswith(f"p{COLUMNS:04d}-")


def _open_span_is_refused(staged: Path) -> str:
    marked = next(
        path for path in sorted(staged.glob("book-*.md")) if _UNRESOLVED in path.read_text()
    )
    text = marked.read_text(encoding="utf-8")
    start = text.index(_UNRESOLVED)
    token = text[start : text.index("}}", start) + 2]
    item = GoldItem(
        id="open-span",
        lang="en",
        question="What is the open span?",
        reference_answer=token,
        source_doc_id=marked.name,
        source_spans=[
            SourceSpan(
                doc_id=marked.name, char_start=start, char_end=start + len(token), text=token
            )
        ],
        provenance="human-authored",
        verified=True,
        split="tuning",
    )
    report = validate_items([item], staged)
    assert any("unresolved marker" in error for error in report["errors"])
    return marked.name


def _disputed_entry(run: Path) -> int:
    queue, _manifest = build_review_queue(run)
    for index, entry in enumerate(queue.entries):
        if not entry.verdict and entry.pdf_page == DISPUTE and entry.reason == "unresolved":
            return index
    raise AssertionError("the planted dispute is not in the queue")


def test_a_recovered_book_is_ingested_cited_gated_and_revised(tmp_path: Path) -> None:
    scan = write_scan(tmp_path / "library" / "scan.pdf")
    registry = make_registry(kill=False)
    run = begin(scan, tmp_path / "runs", registry)
    entry = _disputed_entry(run)
    build_structure(run)
    corpus = tmp_path / "corpus"
    assert _project(run, corpus) == 0
    staged = tmp_path / "staged"
    _hit_traces_to_its_page_and_block(_ingest(corpus, staged), staged)
    marked = _open_span_is_refused(staged)

    apply_review_decision(queue_path(run), entry, f"{ENTER_TEXT}:2")
    resume_run(run, registry=registry)
    build_review_queue(run)
    assert _project(run, corpus) == 1
    revised = tmp_path / "revised"
    _ingest(corpus, revised)
    assert (revised / marked).is_file()
    revisions = [
        path
        for path in corpus.glob("book-*.md")
        if json.loads(path.with_name(path.name + ".metadata.json").read_text()).get("revision_of")
        == marked
    ]
    assert len(revisions) == 1
    ingested = revised / revisions[0].name
    assert ingested.is_file() and DISPUTE_TEXT in ingested.read_text(encoding="utf-8")
