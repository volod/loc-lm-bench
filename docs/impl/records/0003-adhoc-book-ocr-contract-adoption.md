# 0003 -- book-ocr-contract-adoption

## Work contract

A direct request from the owner on 2026-12-02: bind the latest `main` of the
[book-ocr](https://github.com/volod/book-ocr) library into this project, integrate it, run it,
and fix both repositories where the integration fails. book-ocr's Stage 2 tasks
(`book-contract-namespace` and its closing audit) verify this project as the library's first
consumer. They wait on a library release candidate, which does not exist yet, so the owner
named the library's default branch as the pin for now.

The library renamed its record ids, schema URNs, marker token, and stage tool identities from
the `llb.` namespace of this project to `book-ocr` before its first release
([its namespace record](https://github.com/volod/book-ocr/blob/main/docs/impl/records/0032-scanned-book-recovery-book-contract-namespace.md)).
Neither side keeps a compatibility alias before a release, so this project updates its readers
in the same window. In scope: the lock pin, every `book_ocr` import, the artifact registry entry
for the references sidecar, the consumer tests, and the current docs that name the old
identifiers. Out of scope: the library's own code (changes there go through book-ocr's plan),
and any gold set over a real book.

## Implementation and decisions

- **Pin.** `make lock-book-ocr` moved `uv.lock` from `4c6b1bb` to book-ocr `main` at `a1678be`.
  No other package moved; the library's new `rdflib` requirement was already on the lock.
- **What broke.** Against the new pin, two test modules failed to import and five tests failed.
  The artifact registry also refused to build, because its `llb.book-references` entry no longer
  matched the library model, whose id const is `book-ocr.references`.
- **References family.** `src/llb/artifacts/data_prep/families.py` registers the library's
  `book-ocr.references` under its own id (`REFERENCES_SCHEMA_ID`), and `bundles.py` binds
  reference sidecars to it. `llb.artifacts.generation.contract_urn` takes a schema URN's
  namespace from the family id's first segment. The regenerated
  `schemas/artifacts/book-ocr.references/1.0.0.schema.json` is byte-identical to the library's
  published schema, and the stale `llb.book-references` export is removed.
- **Imports onto the library interface.**
  - `rag/cited_corpus.py` reads `contracts.projection.BOOK_OCR_PARSER` in place of an internal
    constant.
  - The mounted parity test hands both command paths the planted engines through
    `cli.context.set_stage_registry` in one parent callback; it no longer monkeypatches
    `runner.default_registry`.
  - The review adapter tests use the library's orphaned-decision fixture and compare whole run
    trees.
  - Tests take the marker prefix and tokens from `contracts.markers` and the synthetic book's
    constants from `testing.synthetic_pages`. The status JSON reads through
    `contracts.catalog.read_current`.
- **Marker policy fails closed.** `src/llb/goldset/markers.py` admits `low-confidence`,
  `orphaned`, and `blank` by name and refuses every other reason, including one a later library
  release adds. Before, it refused only a listed reason, so a new library reason would have been
  admitted as gold evidence. A contract test requires every library reason to sit in exactly one
  set.
- **New contract tests** (`tests/llb/book_ocr/test_book_ocr_contracts.py`):
  - the registered references schema equals the library's;
  - a staged projection's bundle reads every citation and references sidecar through the
    registry;
  - a sidecar that still carries the extraction-era id is refused.
- **Docs.** The current docs, the dev-setup guide, and the `pdf-lane-book-ocr-fallback` plan task
  now name the renamed identifiers and the supported injection point. The
  [library dependency](../current/book-recovery/library-dependency.md) page carries the evidence
  and the one import still outside the interface: `tests/llb/rag/book_fixture.py` uses
  `project.spans` and `project.write` because the pinned public fixture cannot bind a planted
  projection to a PDF digest. book-ocr's branch adds that to `write_projected_document`.

## Acceptance evidence

Status: accepted for the `main` pin.

All runs were on 2026-12-02 on the RTX PRO 3000 Blackwell laptop host (Intel Core Ultra 7 265HX,
CPython 3.13.18).

- **Book seam suite.** The book, review, RAG, graph, gold-set, artifact, and prep test
  directories passed at the pin. They passed again with book-ocr's working tree installed in
  place of the pin (`uv pip install --no-deps -e`); `make venv` then restored the pinned commit.
- **Broken on purpose.** Each new test failed once with its seam broken:
  - a mount that adds an engine plant;
  - references exported under this project's URN;
  - references bound to the citations contract;
  - a bundle reader that ignores `schema_id`;
  - a marker policy that admits an undecided reason.

  Each test passed again with the file restored byte for byte. book-ocr's
  [Stage 2 audit record](https://github.com/volod/book-ocr/blob/main/docs/impl/records/0053-loc-lm-bench-integration-stage-2-implementation-audit.md)
  lists the same breaks.
- **Target scan through the mount.** `make book-ocr` ran the library's release-candidate MinerU
  Standard profile on six frozen-pilot pages of the handbook scan on the GPU, then the review,
  structure, render, validate, project (`local-only`), and `make ingest-corpus` targets. The
  numbers, and the standalone run that reused all 36 stages, are on the
  [library dependency](../current/book-recovery/library-dependency.md) page.
- **`make ci`.** It passed on the final tree: ruff, mypy (1,519 files), 0 spec-plan and
  toolchain findings, artifact contracts current with external validation passing, and 5,000
  tests passed with 4 skipped. `make lint-md` passed.

## Release-candidate pin

On 2026-12-02 the owner tagged book-ocr `v1.0.0rc1` (`4bd2b00`). This project now pins that tag
as its uv git source (`make lock` moved only `book-ocr`, from `a1678be` to `4bd2b00`), and
`make lock-book-ocr` re-resolves the named tag. `tests/llb/rag/book_fixture.py` now plants its
projection with the library's public `write_projected_document(source=..., source_sha256=...)`,
so no import reaches past the library interface. At the tag, the book seam suite and `make ci`
passed, and the six-page target-scan check repeated through the mount with the same results as
at `main`, plus a knowledge package written through `llb book-ocr package`
([library dependency](../current/book-recovery/library-dependency.md)). book-ocr's
`book-contract-namespace` and `stage-2-implementation-audit` closed on this evidence.

## Handoff

The owner merges this branch. Engine environments were reinstalled under the rename the same
day. The next re-pin is book-ocr's final `1.0.0`; a re-pin whose results differ from the
candidate's reopens the library's consumer task. Plan counts: 62 tasks before and after; no
capability or registry row changed in this project.
