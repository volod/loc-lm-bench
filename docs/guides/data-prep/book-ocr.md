# Scanned-Book Recovery From This Checkout (`llb book-ocr`)

Scanned books are recovered by the [book-ocr](https://github.com/volod/book-ocr) library, a base
dependency of this project. `llb book-ocr` is the library's own command mounted on the benchmark
CLI, and every `make book-ocr*` target below runs it with this project's `DATA_DIR`. What each
command does, its options, its outputs, and the recovery-tool survey are the library's
[usage guide](https://github.com/volod/book-ocr/blob/main/docs/guide/usage.md); the targets keep
the same names and variables here and there. For a born-digital PDF use the
[PDF corpus lane](pdf-corpus-prep.md) instead.

## Recover, review, and project a book

```sh
make book-ocr BOOK_PDF=<scan.pdf> BOOK_PAGES=1-40 BOOK_DRY_RUN=1
make book-ocr BOOK_PDF=<scan.pdf> BOOK_PAGES=1-40 BOOK_CONFIG=<profile.yaml>
make book-ocr BOOK_RESUME=<run-dir>                      # after an interruption
make book-ocr-review-queue BOOK_RUN=<run-dir>
make review-workbench REVIEW_PATH=<run-dir>/review/queue.json
make book-ocr BOOK_RESUME=<run-dir>                      # resolve applies the decisions
make book-ocr-structure BOOK_RUN=<run-dir>
make book-ocr-render BOOK_RUN=<run-dir> BOOK_OUTPUT=<vault-dir> BOOK_PAGE_FALLBACK=1
make book-ocr-validate BOOK_DIR=<vault-dir> BOOK_RUN=<run-dir>
make book-ocr-project BOOK_RUN=<run-dir> BOOK_CORPUS=<corpus-dir> BOOK_LICENCE=local-only
```

Runs land under `$DATA_DIR/book-ocr/<run_timestamp>/`. The review workbench is this project's: it
opens the queue the library wrote and records each decision through the library's decision writer.
`BOOK_LICENCE` has no default; a copyrighted scan is `local-only`, and the egress gate refuses it
on every export path. `make book-ocr-engines` lists which recognition engines can run here, and
`make book-survey-install` installs their isolated environments under `$DATA_DIR/venvs/`.

## Ingest the projection and build gold over it

```sh
make ingest-corpus CORPUS_ROOT=<corpus-dir> CORPUS_OUT_DIR=<ingested-dir> CORPUS_MIN_CHARS=1
make validate-goldset GOLDSET=<goldset-jsonl> CORPUS=<ingested-dir>
```

Gold items over the ingested book are drafted and verified like any other corpus
([verification gate](../../impl/current/data-prep/verification-gate.md)). Every chunk of a
projected book carries its PDF pages, and a gold span that overlaps an unresolved marker is
refused. The retrieval and printed-reference graph comparisons over a book are
`make compare-book-retrieval` and its graph lane; the
[book corpus projection](../../impl/current/book-recovery/corpus-projection.md) page states their
inputs, reports, and readings.

## Changing the library

The library is pinned by `uv.lock` to one commit of its default branch. To try a library change
before it is pushed, install the sibling checkout over the locked one with
`uv pip install --no-deps -e <book-ocr-checkout>` (after `source scripts/shared/common.sh` and
`llb_load_env`); `make venv` puts the locked commit back. To adopt pushed library work, run
`make lock-book-ocr` and `make venv`, then `make ci`: the parity and contract tests in
`tests/llb/book_ocr/` are what say the seam still holds
([library dependency](../../impl/current/book-recovery/library-dependency.md)).
