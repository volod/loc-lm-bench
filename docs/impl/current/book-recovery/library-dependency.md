# Book-ocr Library Dependency

How this project depends on [book-ocr](https://github.com/volod/book-ocr) and what it adds on top.
The library's own interface -- the Python API, the mountable command, the export and record
contracts -- is its
[library interface](https://github.com/volod/book-ocr/blob/main/docs/impl/current/book-recovery/library-interface.md)
page.

## Install and pin

`book-ocr` is a base dependency. `pyproject.toml` names `v2.0.0` and `uv.lock` resolves
it to `258e8fe`. The library brings OpenCV, PyMuPDF, `anyascii` (pinned exactly by the
library), and kn-ontology. The ontology library is resolved transitively at its own `v2.0.0`
tag (`056df3d`); this project never imports `kn_ontology` directly, so it names no
kn-ontology reference of its own.
[Release notes](https://github.com/volod/book-ocr/blob/v2.0.0/docs/releases/2.0.0.md)

Change the tag in `[tool.uv.sources]` and run `make lock-book-ocr` to update the pin.
For `1.0.0`, rebuild the review queue with `llb book-ocr review-queue build <run-dir>`
or `make book-ocr-review-queue`. The artifact registry reads `book-ocr.references` at
`1.1.0`, including the `fitted` flag on printed-page locators. Re-project candidate corpora
from their recovery runs before bundling their sidecars.

For `2.0.0`, every projected document opens with YAML front matter naming the book's
citation, so every document filename and every offset changes; logical keys do not. Re-project
and re-ingest a corpus, and regenerate any gold span grounded in a `1.0.0` projection, since
its offsets no longer land. The cited-corpus reader accepts both shapes
([book corpus projection](corpus-projection.md#front-matter-and-offsets)). The default vault
folder moves from `<run>/book/` to `<run>/vault/<citation folder>/`; the `make book-ocr*`
targets and the parity test pass an explicit output, so nothing here assumed the old folder.
[2.0.0 adoption record](../../records/0005-adhoc-book-ocr-v2-release.md)

On 2026-12-02 the pin moved from the extraction commit `4c6b1bb` to book-ocr's `main` at
`a1678be`, and then to the tag `v1.0.0rc1` (`4bd2b00`), moving no other package. The library's
namespace rename changed every identifier this project reads except the shared
`llb.pdf-citations` record: references are `book-ocr.references`, markers are
`{{book-ocr-marker:...}}`, and stage tool identities start with `book-ocr`, so every run and
projection written by the extraction-era pin is invalid -- the library refuses to resume such a
run. Re-run the recovery and re-project before ingesting again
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
| `recovery.review.constants` (decision verbs), `recovery.review.io` (read and locate queue) | the workbench adapter and tests | yes, the Python API |
| `recovery.review.{build,decide}`, `recovery.publication.projection.build`, `recovery.document.structure.build`, `recovery.pipeline.runner` | the workbench adapter and tests | yes, the Python API |
| `testing.*` (`synthetic_book`, `synthetic_pages`, `review_run`, `project_sample`, `projected`, `scan`) | tests; `projected.write_projected_document(source=..., source_sha256=...)` plants the comparison's projection bound to a generated PDF's digest | yes, the consumer fixtures |

Every import is on the library's interface, so a library release that keeps its interface keeps
this project's tests passing; one that moves a name fails them here, which is where it should
fail.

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
| `src/llb/review/adapters/book_queue.py` | The review workbench adapter: shows a queue entry and writes the decision through `book_ocr.recovery.review.decide.apply_review_decision` |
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
3.13.18), with the release candidate `v1.0.0rc1` installed from its tag, every test above passed,
and `make ci` passed. Each test added during the namespace adoption failed once with its seam
broken on purpose: a mount that adds an engine plant, a references URN in this project's
namespace, the references sidecar bound to the citations contract, a bundle reader that drops
`schema_id`, and a marker policy that admits an undecided reason. A difference in parity outside
the run id and wall-clock fields, or a library field rename the contract tests miss, would
overturn it.

The same day, at the tag, the mounted command ran the library's release-candidate MinerU
Standard profile (MinerU 4.2.3, on the NVIDIA GPU through WebGPU and llama.cpp) on six
frozen-pilot pages of the 1,067-page handbook scan -- PDF 18, 131, 258, 768, 963, and 1006: a
plain page, an upside-down page, dense formulas, a large table with diagrams, a table at the
gutter, and the index. `make book-ocr` recovered all six with 36 of 36 stages done in 48.7 s wall
(44.8 s of it the engine, 102 blocks); the review queue, structure, render, and validate targets
passed with zero findings, and `make book-ocr-project` wrote 7 `local-only` documents.
`make ingest-corpus` ingested 7 of 7; the cited-corpus reader verified each citation partition,
62 of 62 chunks carry PDF pages, all within the six, the corpus bundle read 7 citation and 7
references sidecars through the registry, and the egress gate refused all 7 documents. The
library's standalone `book-ocr`, run with `--reuse-from` on the mounted run, reused 36 of 36
stages -- every cache key agreed -- and its vault and corpus were byte-identical apart from the
run id, the wall clock, and the processing report's reuse counts. `llb book-ocr package` and the
standalone `book-ocr package` wrote 33-member knowledge packages whose members agreed byte for
byte except the metadata sidecars, which name the run. The real run planted no unresolved marker
(MinerU reports no confidence), so the marker refusal rests on the synthetic tests. A stage the
standalone run had to recompute would overturn the key parity.

## Final release verification

On 2026-12-07 the GeForce RTX 5050 Laptop host ran `make book-ocr` with book-ocr `v1.0.0`
on the same six frozen-pilot PDF pages. MinerU Standard 4.2.3 ran the layout stage with ONNX
on WebGPU over Vulkan and the llama.cpp GPU policy. The mount completed all 36 stages in
86.36 s wall. Standalone `book-ocr run --reuse-from` reused all 36 stages in 1.38 s.

Both vaults validated without findings or warnings. Both projections produced seven documents.
Of 29 corpus files, 22 were byte-identical between the independent runs. The seven governance
sidecars differed only in `acquisition_run_id` and `capture_time`. Projecting the same mounted
run through standalone `book-ocr` gave byte-identical bytes for all 29 files. Each validated
package had 34 members, 27 byte-identical and seven with the same two metadata differences.
The extra member since the candidate is the scan-condition record. A cache miss, a GPU fallback,
or a difference outside those fields would fail parity.
[Final release record](../../records/0004-adhoc-book-ocr-final-release.md)
