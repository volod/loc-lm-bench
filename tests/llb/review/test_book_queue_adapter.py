"""The review workbench drives a book-ocr queue exactly as the library's decision writer does."""

from pathlib import Path

from book_ocr.recovery.review.build import build_review_queue
from book_ocr.recovery.review.decide import apply_review_decision
from book_ocr.recovery.review.io import queue_path, read_queue
from book_ocr.testing.review_run import body, write_orphaned_queue, write_run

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
    path = write_orphaned_queue(tmp_path)
    (prior,) = read_queue(path).entries[0].priors
    record = BookQueueAdapter(path).record(0)
    assert prior.replacement and prior.replacement in record.sections[2].text


def _files(run: Path) -> dict[str, bytes]:
    return {
        path.relative_to(run).as_posix(): path.read_bytes()
        for path in sorted(run.rglob("*"))
        if path.is_file()
    }


def test_adapter_matches_the_decision_writer(tmp_path: Path) -> None:
    library = write_run(tmp_path / "library", body(""))
    adapted = write_run(tmp_path / "adapted", body(""))
    build_review_queue(library)
    build_review_queue(adapted)
    before = _files(adapted)
    apply_review_decision(queue_path(library), 0, "accept-raw")
    BookQueueAdapter(queue_path(adapted)).apply(0, "accept-raw")
    # Every file the library's writer touches -- the queue and the persisted reviewer edit --
    # holds the same bytes when the workbench writes the decision.
    after = _files(adapted)
    assert after == _files(library)
    changed = {name for name in after if before.get(name) != after[name]}
    assert queue_path(adapted).relative_to(adapted).as_posix() in changed and len(changed) >= 2
    assert open_review(queue_path(adapted)).kind == "book-review-queue"
    assert open_review(adapted).kind == "book-review-queue"
