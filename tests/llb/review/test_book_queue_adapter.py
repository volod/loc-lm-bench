"""The review workbench drives a book-ocr queue exactly as the library's decision writer does."""

from pathlib import Path

from book_ocr.contracts.resolve import CorrectionEdit
from book_ocr.ledger.assemble import assemble
from book_ocr.resolve.anchor import block_anchor
from book_ocr.resolve.apply import resolve_page
from book_ocr.resolve.io import decisions_path, read_decisions
from book_ocr.review.build import build_review_queue
from book_ocr.review.decide import apply_review_decision
from book_ocr.review.io import queue_path
from book_ocr.testing.review_run import (
    HEIGHT,
    WIDTH,
    body,
    choice,
    read_page_ledger,
    store,
    write_run,
)

from llb.review.adapters.book_queue import BookQueueAdapter
from llb.review.core import ReviewNavigator
from llb.review.registry import open_review


def test_reopening_the_queue_resumes_at_the_pending_entry(tmp_path: Path) -> None:
    run = write_run(
        tmp_path,
        body("", y0=0, y1=30),
        body("weak", confidence=0.89, y0=80, y1=120),
    )
    build_review_queue(run)
    adapter = BookQueueAdapter(queue_path(run))
    adapter.apply(0, "accept-raw")
    reopened = BookQueueAdapter(queue_path(run))
    assert reopened.first_pending() == 1
    assert ReviewNavigator(reopened).index == 1


def test_an_orphaned_decision_shows_its_old_text(tmp_path: Path) -> None:
    run = write_run(tmp_path, body("alpha"))
    build_review_queue(run)
    ledger = read_page_ledger(run)
    block = ledger.blocks[0]
    edit = CorrectionEdit(
        edit_id="reviewer:old",
        page_id=ledger.page_id,
        block_id=block.block_id,
        anchor=block_anchor(block),
        author="reviewer",
        start=0,
        end=len("alpha"),
        raw_text="alpha",
        replacement="beta",
        evidence="enter-text",
        source="review:old",
    )
    changed = assemble("p0001", 1, WIDTH, HEIGHT, (body("alphabet"),))
    overlay, resolved = resolve_page(changed, choice(), [edit])
    store(run, changed, resolved, overlay)
    build_review_queue(run)
    record = BookQueueAdapter(queue_path(run)).record(0)
    assert "beta" in record.sections[2].text


def test_adapter_matches_the_decision_writer(tmp_path: Path) -> None:
    library = write_run(tmp_path / "library", body(""))
    adapted = write_run(tmp_path / "adapted", body(""))
    build_review_queue(library)
    build_review_queue(adapted)
    apply_review_decision(queue_path(library), 0, "accept-raw")
    BookQueueAdapter(queue_path(adapted)).apply(0, "accept-raw")
    assert queue_path(library).read_bytes() == queue_path(adapted).read_bytes()
    assert decisions_path(library).read_bytes() == decisions_path(adapted).read_bytes()
    assert open_review(queue_path(adapted)).kind == "book-review-queue"
    assert open_review(adapted).kind == "book-review-queue"
    assert read_decisions(decisions_path(adapted)).edits[0].author == "reviewer"
