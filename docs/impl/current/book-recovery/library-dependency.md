# Book-ocr Library Dependency

How this project depends on [book-ocr](https://github.com/volod/book-ocr) and what it adds on top.
The library's own interface -- the Python API, the mountable command, the export and record
contracts -- is its
[library interface](https://github.com/volod/book-ocr/blob/main/docs/impl/current/book-recovery/library-interface.md)
page.

## Install and pin

`book-ocr` is a base dependency in `pyproject.toml`, resolved from the uv git source
`https://github.com/volod/book-ocr` with no tag or revision, and `uv.lock` pins one commit of the
library's default branch. `make lock` keeps that pin; `make lock-book-ocr` moves it to the
library's latest default-branch commit, and nothing else does, so a newer library never arrives as
a side effect. Pinning a release tag replaces the bare source once the library publishes one.
The library brings OpenCV (pinned `opencv-python-headless==5.1.0.95`) and PyMuPDF `<2`; neither
is declared here any more.

On 2026-11-28, `make lock` added `book-ocr` 0.1.0 at commit `4c6b1bb` -- book-ocr's `main` after
the extraction was merged -- and moved no other package; `make venv` installed it from that commit
(not editable), and `make lock-drift` reported every declared package on the lock.

With that install, `make ci` passed on 2026-11-28 (4,996 tests, 4 skipped). The full `make test`
passed every test but one, 5,044 of 5,045: the GPU-guard scan of installed packages expects the
vLLM stack (`cutlass`), which only `make venv` with vLLM enabled builds and which this venv never
held -- a host fact, not the library's. A fresh `uv sync --locked --extra dev` on Python 3.12, as
GitHub CI installs, resolved the same commit and passed the book seam, gold-set, and data-prep
tests under CI's marker selection (492 passed). Syncing to the lock also exposed an off-lock
DeepEval 4.0.7 the judge's Ukrainian prompts depend on; the `rag` extra now requires it
([scoring](../rag-core/scoring.md)).

For local co-development before a library change is pushed, install the sibling checkout into the
venv without touching the lock: `uv pip install --no-deps -e <book-ocr-checkout>`. `make venv`
reinstalls the locked commit.

## What this project imports

Every `book_ocr` import, against the library's
[interface](https://github.com/volod/book-ocr/blob/main/docs/impl/current/book-recovery/library-interface.md):

| Import | Where | On the interface |
| --- | --- | --- |
| `cli.book_app` | the mount | yes |
| `contracts.projection`, `contracts.references`, `contracts.markers` | ingest, fingerprints, bundles, the graph, the marker policy, the artifact registry | yes, the export contracts |
| `contracts.review.QUEUE_SCHEMA_ID`, `contracts.review.ReviewQueueEntry` | review registry and workbench adapter | yes, a registered record family |
| `review.decide.apply_review_decision`, `project.build.project_corpus`, `structure.build.build_structure`, `review.build.build_review_queue`, `runner.resume_run` | the workbench adapter and tests | yes, the Python API |
| `testing.*` | tests | yes, the consumer fixtures |
| `project.constants.PARSER` | `src/llb/rag/cited_corpus.py`: recognizes a projected document by its citation `parser` | no |
| `review.constants`, `review.io.read_queue` | `src/llb/review/adapters/book_queue.py`: decision verbs, kind order, reading the queue | no |
| `contracts.structure.ITEM_KINDS` | `src/llb/graph/book_references.py`: the technical citation kinds | no; a record family this project otherwise never reads |
| `runner.default_registry` (monkeypatched) | `tests/llb/book_ocr/test_book_ocr_parity.py`: injects the planted engines under both commands | no |
| `project.spans`, `project.write`, `ledger.assemble`, `resolve.*`, `contracts.resolve` | `tests/llb/rag/book_fixture.py`, `tests/llb/review/test_book_queue_adapter.py`: plant a projection, make an orphaned decision | no |

Each "no" is an export the library owes rather than code to copy here; book-ocr's
`book-ocr-library-extraction-audit` carries the list. Until it lands, an upgrade that moves one of
these names fails this project's tests, which is where it should fail.

## `llb book-ocr`

`src/llb/cli/book_ocr.py` mounts the library's Typer app, `book_ocr.cli.book_app`, as
`llb book-ocr`, so every subcommand and option is the library's. The mount's one addition is the
data root: its callback sets `DATA_DIR` to this project's absolute data root
(`llb.core.paths.resolve_data_dir`, which reads `.env` and resolves against the project root)
before a subcommand runs, so runs, survey environments, and engine logs land under this project's
`$DATA_DIR`. The `make book-ocr*` and `make book-survey-*` targets in `make/data-prep/book.mk` run
through the mount.

## What stays here

| Module | Role |
| --- | --- |
| `src/llb/cli/book_ocr.py` | The `llb book-ocr` mount |
| `src/llb/review/adapters/book_queue.py` | The review workbench adapter: shows a queue entry and writes the decision through `book_ocr.review.decide.apply_review_decision` |
| `src/llb/graph/book_inputs.py`, `book_references.py`, `book_store.py` | The printed-reference graph over a projection |
| `src/llb/rag/cited_corpus.py`, `src/llb/rag/book_comparison/` | The paired retrieval and graph readings |
| `src/llb/artifacts/data_prep/families.py` | Registers `llb.book-references` from the library's model, because ingest and corpus bundles carry the sidecar |
| `src/llb/goldset/markers.py` | Which marker reasons refuse a gold span |

The library's 18 run families are not registered here: nothing in this project reads a run's
internal records; their schemas live with the library.

## The seam's tests

| Test | What it holds |
| --- | --- |
| `tests/llb/book_ocr/test_book_ocr_parity.py` | One planted synthetic book through run, review queue, structure, render, validate, and project under `llb book-ocr` and under the library's own `book-ocr`: every byte of the run, the vault, and the corpus identical except the run id and wall-clock fields |
| `tests/llb/book_ocr/test_book_ocr_contracts.py` | The sidecar suffixes, citation fields, licence classes, and marker reasons the library writes agree with this project's contracts; a projected citation sidecar validates as `PdfCitations` |
| `tests/llb/book_ocr/test_book_projection_ingest.py`, `test_book_synthetic_ingest.py` | Ingest, chunk provenance, gold-span refusal, egress refusal, and revisions ([book corpus projection](corpus-projection.md)) |
| `tests/llb/review/test_book_queue_adapter.py` | The workbench resumes at the first pending entry, shows an orphaned decision's old text, and writes the same bytes as the library's decision writer |
| `tests/llb/cli/test_cli_book_ocr.py` | `llb book-ocr run`, `status`, and resume through the mount |

On 2026-11-28, on the RTX PRO 3000 Blackwell laptop host (Intel Core Ultra 7 265HX), CPU only,
the parity fixture passed with the library installed from its sibling checkout: the two command
paths agreed on every cache key, block id, vault file, and corpus file, and differed only in the
run id, `created_at`, `duration_s`, event timestamps, `capture_time`, and the absolute `run_dir`.
A difference anywhere else would overturn it.
