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

On 2026-12-02, `make lock-book-ocr` moved the pin from `4c6b1bb` (the extraction) to `a1678be`,
book-ocr's `main` after its Stage 1 namespace rename and source-ontology work, and moved no
other package; the library's new `rdflib` requirement was already on the lock. `make venv`
installed that commit (not editable). The rename changed every identifier this project reads
except the shared `llb.pdf-citations` record: references are `book-ocr.references`, markers are
`{{book-ocr-marker:...}}`, and stage tool identities start with `book-ocr`, so every run and
projection written by the earlier pin is invalid -- the library refuses to resume such a run.
Re-run the recovery and re-project before ingesting again
([adoption record](../../records/0003-adhoc-book-ocr-contract-adoption.md)).

For local co-development before a library change is pushed, install the sibling checkout into the
venv without touching the lock: `uv pip install --no-deps -e <book-ocr-checkout>`. `make venv`
reinstalls the locked commit.

## What this project imports

Every `book_ocr` import, against the library's
[interface](https://github.com/volod/book-ocr/blob/main/docs/impl/current/book-recovery/library-interface.md):

| Import | Where | On the interface |
| --- | --- | --- |
| `cli.book_app`, `cli.context.set_stage_registry` | the mount; the parity test injects the planted engines under both command paths | yes |
| `contracts.projection` (`BOOK_OCR_PARSER`, sidecar suffixes), `contracts.references` (`BookReferences`, `REFERENCES_SCHEMA_ID`), `contracts.markers`, `contracts.structure.ITEM_KINDS` | ingest, fingerprints, bundles, the cited-corpus reader, the graph, the marker policy, the artifact registry | yes, the export contracts |
| `contracts.catalog` (`read_current`, `schema_exports`) | tests: the status JSON as a current record; the registered references schema against the library's | yes |
| `contracts.review.QUEUE_SCHEMA_ID`, `contracts.review.ReviewQueueEntry` | review registry and workbench adapter | yes, a registered record family |
| `review.constants` (decision verbs), `review.io.read_queue`, `review.io.queue_path` | the workbench adapter and tests | yes, the Python API |
| `review.decide.apply_review_decision`, `project.build.project_corpus`, `structure.build.build_structure`, `review.build.build_review_queue`, `runner.resume_run` | the workbench adapter and tests | yes, the Python API |
| `testing.*` (`synthetic_book`, `synthetic_pages`, `review_run`, `project_sample`, `scan`) | tests | yes, the consumer fixtures |
| `project.spans`, `project.write` | `tests/llb/rag/book_fixture.py`: plants a projection bound to a generated PDF's digest | no |

The one "no" is a test fixture that binds a planted projection to a source PDF's digest, which the
pinned `testing.projected.write_projected_document` cannot express. book-ocr's
`book-contract-namespace` work adds `source` and `source_sha256` to it; move the fixture onto it
when the pin reaches that change. Until then an upgrade that moves one of those names fails this
project's tests, which is where it should fail.

## `llb book-ocr`

`src/llb/cli/book_ocr.py` mounts the library's Typer app, `book_ocr.cli.book_app`, as
`llb book-ocr`, so every subcommand and option is the library's. The mount's one addition is the
data root: its callback sets `DATA_DIR` to this project's absolute data root
(`llb.core.paths.resolve_data_dir`, which reads `.env` and resolves against the project root)
before a subcommand runs, so runs, survey environments, and engine logs land under this project's
`$DATA_DIR`. The `make book-ocr*` and `make book-survey-*` targets in `make/data-prep/book.mk` run
through the mount. Engine environments therefore live under this project's
`$DATA_DIR/venvs/book-<env>/`; one installed before the library's rename records its resolution
as `llb-freeze.txt` rather than `book-ocr-freeze.txt`, and the library then reads the dewarper
version as `installed`, so reinstall it once with `make book-survey-install`.

## What stays here

| Module | Role |
| --- | --- |
| `src/llb/cli/book_ocr.py` | The `llb book-ocr` mount |
| `src/llb/review/adapters/book_queue.py` | The review workbench adapter: shows a queue entry and writes the decision through `book_ocr.review.decide.apply_review_decision` |
| `src/llb/graph/book_inputs.py`, `book_references.py`, `book_store.py` | The printed-reference graph over a projection |
| `src/llb/rag/cited_corpus.py`, `src/llb/rag/book_comparison/` | The paired retrieval and graph readings |
| `src/llb/artifacts/data_prep/families.py` | Registers the library's `book-ocr.references` family under its own id and model, because ingest and corpus bundles carry the sidecar; its schema export is byte-identical to the library's |
| `src/llb/goldset/markers.py` | Which marker reasons refuse a gold span; a reason this project has not admitted refuses |

The library's 18 run families are not registered here: nothing in this project reads a run's
internal records; their schemas live with the library.

## The seam's tests

| Test | What it holds |
| --- | --- |
| `tests/llb/book_ocr/test_book_ocr_parity.py` | One planted synthetic book through run, review queue, structure, render, validate, and project under `llb book-ocr` and under the library's own `book-ocr`, both given the planted engines by the library's supported `set_stage_registry`: every byte of the run, the vault, and the corpus identical except the run id and wall-clock fields, and the mount's data root in effect |
| `tests/llb/book_ocr/test_book_ocr_contracts.py` | The sidecar suffixes, citation fields, licence classes, and marker reasons agree with this project's contracts; every library reason has an explicit gold-span decision and an undecided one refuses; a projected citation sidecar validates as `PdfCitations`; the registered references schema equals the library's published schema byte for byte; a staged projection's bundle reads every citation and references sidecar through the registry |
| `tests/llb/book_ocr/test_book_projection_ingest.py`, `test_book_synthetic_ingest.py` | Ingest, chunk provenance, gold-span refusal, egress refusal, and revisions ([book corpus projection](corpus-projection.md)) |
| `tests/llb/review/test_book_queue_adapter.py` | The workbench resumes at the first pending entry, shows the old text of the library's orphaned-decision fixture, and leaves every file of the run byte-identical to the library's decision writer |
| `tests/llb/cli/test_cli_book_ocr.py` | `llb book-ocr run`, `status`, and resume through the mount; the status JSON reads as a current library record |

On 2026-12-02, on the RTX PRO 3000 Blackwell laptop host (Intel Core Ultra 7 265HX, CPython
3.13.18), with the pinned `a1678be` installed, every test above passed, and each test added that
day failed once with its seam broken on purpose: a mount that adds an engine plant, a references
URN in this project's namespace, the references sidecar bound to the citations contract, and a
marker policy that admits an undecided reason. The same suite also passed with book-ocr's working
tree installed in place of the pin. A difference in parity outside the run id and wall-clock
fields, or a library field rename the contract test misses, would overturn it.

The same day the mounted command ran the library's release-candidate MinerU Standard profile
(MinerU 4.2.3, on the NVIDIA GPU through WebGPU and llama.cpp) on six frozen-pilot pages of the
1,067-page handbook scan -- PDF 18, 131, 258, 768, 963, and 1006: a plain page, an upside-down
page, dense formulas, a large table with diagrams, a table at the gutter, and the index.
`make book-ocr` recovered all six with 36 of 36 stages done in 49 s wall (45.6 s of it the
engine, 102 blocks); the review queue, structure, render, and validate targets passed with zero
findings, and `make book-ocr-project` wrote 7 `local-only` documents. `make ingest-corpus`
ingested 7 of 7; the cited-corpus reader verified each citation partition, 62 of 62 chunks carry
PDF pages, all within the six, the corpus bundle read 7 citation and 7 references sidecars
through the registry, and the egress gate refused all 7 documents. The library's standalone
`book-ocr`, run with `--reuse-from` on the mounted run, reused 36 of 36 stages -- every cache key
agreed -- and its vault and corpus were byte-identical apart from the run id, the wall clock, and
the processing report's reuse counts. The real run planted no unresolved marker (MinerU reports no
confidence), so the marker refusal rests on the synthetic tests. A stage the standalone run had to
recompute would overturn the key parity.
