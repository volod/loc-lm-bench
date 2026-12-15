# Book Corpus Projection in the Benchmark

What this project does with a book that the [book-ocr](https://github.com/volod/book-ocr) library
recovered and projected: ingest it like any other corpus, keep its page provenance on every chunk,
refuse a gold span over an unresolved marker, refuse a `local-only` book on egress, and read
retrieval and the book's printed-reference graph over it. How the library writes the projection --
content rules, sidecars, ids, revisions -- is its own [corpus
projection](https://github.com/volod/book-ocr/blob/main/docs/impl/current/book-recovery/corpus-projection.md)
page.

## Ingesting a projection

```sh
make book-ocr-project BOOK_RUN=<run-dir> BOOK_CORPUS=<corpus-dir> BOOK_LICENCE=local-only
make ingest-corpus CORPUS_ROOT=<corpus-dir>
```

A projected document is Markdown with three sidecars, named by the library's
`book_ocr.contracts.projection`. Ingest reads `<doc>.metadata.json` as the governance sidecar
([mixed-corpus ingestion](../data-prep/ingestion-corpora.md)), copies `<stem>.citations.json` --
the same `llb.pdf-citations` record the PDF lane writes -- and `<doc>.references.json` with the
document, and removes both when the document goes stale. The document fingerprint folds the
reference sidecar in, and a corpus bundle lists it as a member. Chunk page metadata comes from the
citation sidecar, so every chunk of a recovered book names its PDF pages.

The library writes an unresolved span as a `{{book-ocr-marker:<reason>:<block>:<start>-<end>}}`
token whose format is `book_ocr.contracts.markers`. Which reasons refuse a gold span is this
project's policy (`src/llb/goldset/markers.py`): `unresolved`, `empty`, `omission`, and
`page-failed` refuse; `low-confidence` and `orphaned` (which prefix text the library kept) and
`blank` do not. The policy fails closed: a reason the library adds before this project decides
about it refuses the span, and the contract test fails until the reason is placed in one set.
The redistribution class the operator declared at projection is the document's `licence`, and
the [egress boundary](../../../design/spec.md#data-egress-boundary) refuses a `local-only`
document on every export path.

| Module | Role |
| --- | --- |
| `src/llb/prep/corpus/ingest_text.py` | Copies the citation and reference sidecars beside a text document |
| `src/llb/prep/corpus/fingerprints.py` | Folds the reference sidecar into the document fingerprint |
| `src/llb/artifacts/bundles.py` | Lists reference sidecars as bundle members |
| `src/llb/goldset/markers.py` | The gold-span refusal over a marker, with the library's token regex |
| `src/llb/rag/cited_corpus.py` | Reads a projection's documents with their citations for the readings below |

### Front matter and offsets

Since book-ocr `2.0.0` a projected document opens with front matter,
`---\ntitle: "<extended name>"\n---\n\n`, where the extended name is the section plus the book's
citation. The front matter belongs to the character span of the document's first cited page
and carries no block. The citation sidecar records its length as `diagnostics.text_start`. Every
offset counts from the start of the file. The page character spans still partition the whole
text. Each page's `text_start` equals its `char_start`, except the first cited page, whose
`text_start` is the diagnostic. `src/llb/rag/cited_corpus.py` checks exactly that partition
and reads a missing diagnostic as `0`, so a `1.0.0` projection still reads. Ingest and chunking
keep the front matter, so a chunk that holds it is cited to that first page and its title is
retrievable text.
The printed-reference graph builds only from blocks, so it never cites the front matter.

Tests: `tests/llb/book_ocr/test_book_projection_ingest.py` (idempotent ingest, chunk pages, the
marker refusal before and after a reviewer revision, the `local-only` export refusal, a removed
document taking its sidecar) and `tests/llb/book_ocr/test_book_synthetic_ingest.py` (the
library's planted book ingested, a lexical hit traced to its PDF page and block, a gold span over
the open dispute refused, the reviewer's revision ingested beside the original), both over
`book_ocr.testing` fixtures. `tests/llb/book_ocr/test_book_ocr_contracts.py` pins the sidecar
names, the citation fields, the licence classes, and the marker reasons against this project's
own contracts.

### Ingest of the provisional slice

On 2026-11-24, on the RTX PRO 3000 Blackwell laptop host (12 GB), CPU only, the library projected
the 50-page RapidOCR 3.10.0 slice of the 1,067-page target scan (PDF pages 1-40 and 290-299) as
`local-only`: 50 documents, 212,609 characters.

**Ingest.** `ingest-corpus` with the default 500-character floor admitted 44 of the 50
documents and skipped 6. It copied 44 citation sidecars. A second ingest left the document
fingerprints unchanged. Fixed chunks of 180 characters produced 1,194 chunks. Every chunk
carried a PDF page range, and those ranges cover all 50 PDF pages of the slice.

**What would overturn it.** An ingested chunk with no page range, or a page of this slice outside
every chunk range. A second ingest that changes a document fingerprint. A `local-only` export of
this projection that writes a training file.

## Paired retrieval reading

Convert the same PDF with the existing PDF lane and keep its conversion manifest and citations.
Run both corpora against the accepted gold JSONL grounded in the release projection.

```sh
make pdf-to-markdown PDF_DIR=<single-pdf-dir> PDF_OUT_DIR=<baseline-dir>
make compare-book-retrieval BOOK_CORPUS=<pinned-projection-dir> BOOK_BASELINE=<baseline-dir> \
  GOLDSET=<accepted-goldset-jsonl> CONFIG=<run-config-yaml> RAG_K=<cutoff> \
  BOOK_RETRIEVAL_MDE=<minimum-detectable-delta>
```

The baseline retains the existing PDF parser and its language configuration. The comparison
checks the conversion manifest's source PDF checksum against every projection citation sidecar.
The join uses the one-based PDF page, even when the source filenames or printed numbers differ.
Before indexing it refuses unverified rows, duplicate IDs, stale spans, unresolved markers, and
invalid page provenance. Use the pinned projection directory that holds the accepted text and
citations.

Both lanes build fresh FAISS indexes through the same builder as `make build-index`, with one
encoder, chunking configuration, duplicate policy, retrieval mode, and fusion configuration.
The comparison retrieves each question once per lane, using the same top-k cutoff. Each item
has two ranks in each lane.

- The **span rank** is the first chunk that overlaps a labeled projected span or its matching
  occurrence in the baseline. Matches are mapped on the originating PDF page. Matching allows
  different whitespace and preserves case, signs, and digits. If a label crosses a page break,
  each nonempty page fragment maps independently.
- The **page rank** is the first chunk that overlaps text on any of the item's source PDF pages.
  The rank follows exact citation offsets for each chunk occurrence, including collapsed
  duplicates. A chunk can hit the right page even when its OCR missed the span.

The report gives recall@k and mean reciprocal rank truncated at k for both readings. The two
baseline-text slices use the full mapped source evidence. An item enters
`baseline_text_present` only if every labeled page fragment appears in the baseline page text.
The missing slice includes partial evidence and omitted pages. The report gives the number of
fragments present per item.

`report.json` and the two indexes are written under
`$DATA_DIR/compare-book-retrieval/<run_timestamp>/`. The report includes input digests, index and
retrieval settings, paired first-hit ranks by gold item ID, and a paired delta with a percentile
interval and win/loss/tie counts for each metric and slice. The slice verdict follows span
recall@k. The [paired evidence gate](../rag-core/paired-verdicts.md) requires enough differing
items to call a gain or regression. A gain also clears the calibrated sign-flip test. The
default interval is 95% with 2,000 shared resamples per slice and seed 13. Override those values
with `RETRIEVAL_CONFIDENCE`, `RETRIEVAL_RESAMPLES`, and `RETRIEVAL_SEED`.

Declare the smallest material delta with `BOOK_RETRIEVAL_MDE`. Each metric reports the item
count needed at the observed variance and discordance rate for that target at 80% power, and the
variance-based MDE the reached sample can resolve. This uses realized sensitivity from the paired
ranks. The direction of the verdict follows the intervals and evidence gate. The command performs
retrieval evaluation only.

### Planted retrieval fixture

On 2026-11-28 on an Intel Core Ultra 7 265HX host, `make pdf-to-markdown` with PyMuPDF4LLM
converted a 13-page generated PDF with embedded text. The planted projection and 12 synthetic
verified items were generated by `tests/llb/rag/book_fixture.py`. Two runs of
`make compare-book-retrieval` used CPU FAISS and the fixture's 12-dimensional locator encoder,
page chunking at 256 characters with zero overlap, flat retrieval, k=1, an MDE of 0.25, and the
default resampling settings. Their reports matched byte for byte. The comparison indexes matched
the standalone `make build-index` outputs byte for byte. The projection indexed 13 chunks and
the baseline 14, including its source header.

At k=1, recall and MRR agree within each reading. Intervals and win/loss/tie counts are for
projection minus baseline.

| Slice (items) | Reading | Projection | Baseline | Delta (95% interval) | Wins/losses/ties | Verdict |
| --- | --- | ---: | ---: | --- | --- | --- |
| All (12) | Span | 0.50 | 0.50 | 0.00 [-0.50, 0.50] | 6/6/0 | Inconclusive |
| All (12) | Page | 0.50 | 1.00 | -0.50 [-0.75, -0.25] | 0/6/6 | Regressed |
| Baseline text present (6) | Span and page | 0.00 | 1.00 | -1.00 [-1.00, -1.00] | 0/6/0 | Regressed |
| Baseline text missing (6) | Span | 1.00 | 0.00 | +1.00 [+1.00, +1.00] | 6/0/0 | Improved |
| Baseline text missing (6) | Page | 1.00 | 1.00 | 0.00 [0.00, 0.00] | 0/0/6 | Inconclusive |

The overall span tie hides the two planted effects. Six baseline page hits carry altered
evidence. The six surviving baseline spans each beat a projection query routed to a decoy page.
Each unanimous six-item direction reaches the evidence floor with exact sign-test p=0.03125.
The overall span sample's estimated resolvable MDE is 0.845. Its observed variance prices the
declared 0.25 effect at 137 items, so the 12-item reading is inconclusive at that target.

A different rank or split on these inputs, a span hit on the decoy page, a changed replay, or an
index build with unequal settings breaks the fixture. Tests in
`tests/llb/rag/test_book_comparison.py` also pin the first hit at a later rank, a partially
mapped cross-page span, numeric substitutions, and input refusal. The real-book comparison
follows human reference and gold review.

## Printed-reference graph reading

Build a structural graph and a FAISS index over the same pinned release projection. Re-project
from the ledger into a fresh directory if the sidecars predate the technical spans and index page
offsets. Use the same YAML settings and verified gold as the
[paired retrieval reading](#paired-retrieval-reading).

```sh
make build-graph BOOK_CORPUS=<pinned-projection-dir> CONFIG=<run-config-yaml>
make build-index CORPUS=<pinned-projection-dir> CONFIG=<run-config-yaml>
make compare-graph-fusion BOOK_CORPUS=<pinned-projection-dir> GOLDSET=<accepted-goldset-jsonl> \
  CONFIG=<run-config-yaml> RAG_K=<cutoff> FUSION_MDE=<minimum-detectable-delta> NOISE_FLOOR=1
```

The separate graph lives under `$DATA_DIR/llb/graph/book-references/generations/<run_timestamp>/`.
`src/llb/graph/book_inputs.py` checks source checksums and exact projected block offsets.
`src/llb/graph/book_references.py` builds the
[structural vocabulary](../../../design/graph-ontology-schema.md#printed-book-structure) from
citation cues, hierarchy and page spans, and index entries. Each node mention and edge evidence
carries the document ID, character offsets, and exact projected text. Generated headings and
marker-only fragments supply no evidence. Resolved cues in their own defining block supply
the label rather than a citation edge.

The library's projection (`book_ocr.recovery.publication.projection.technical`) associates a
detached label with its
technical body
by the matching equation number, the table's recorded caption, or an unambiguous adjacent
label in the same column. The projection records both exact spans even across packed documents.
The graph keeps them as mentions of one node. A lexical link to a citing section can therefore
reach the cited grid or display in one `cites` hop. Index terms use the existing lexical linker.
Each `indexes` edge carries the document span of its printed page token or range. The vault
linker and projection use the same index-line reader for continuation lines.

The book mode of `compare-graph-fusion` compares the vector, `local_khop`, and fixed-weight
fused lanes. It uses the prebuilt index, the graph's recorded radius (one hop by default), and
the shared configuration's chunking, encoder, duplicate policy, vector mode, and fusion settings.
`ppr` joins the reading when that strategy becomes available. The report states its availability.
The command refuses stale stores and invalid or unverified gold before retrieving.
`SPLIT` defaults to `final` in Make. Set `SPLIT=` to read every verified item. Use
`FUSION_BOOTSTRAP_RESAMPLES`, `RETRIEVAL_CONFIDENCE`, and `RETRIEVAL_SEED` to match the
resampling settings of an earlier book reading.

`src/llb/rag/book_comparison/graph_run.py` writes `comparison.json` and `run_config.json`
under `$DATA_DIR/compare-book-reference-graph/<run_timestamp>/`. The report binds the corpus,
gold, and both stores by digest and records scored retrieval occurrences with their offsets.
It reports all items and slices by whether any verified gold span overlaps a table, equation,
or figure block. Each slice gives complete-span recall (`all_spans_at_k`), span coverage, and
the book's first-hit span and page metrics. The paired deltas use shared bootstrap draws and
the minimum-evidence gate. `FUSION_MDE` declares the smallest material effect for the
sensitivity calculation at 80% power. `NOISE_FLOOR=1` adds the score-jitter diagnostics for
first-hit recall and MRR on each nonempty slice.

### Synthetic graph fixture

On 2026-11-28 on an Intel Core Ultra 7 265HX host, the three Make targets ran CPU-only over
the 11-page synthetic scan and 12 planted verified questions in
`tests/llb/rag/book_graph_fixture.py`. Two graph builds wrote byte-identical files for
20 nodes and 22 edges (15 `contains`, 5 `cites`, 2 `indexes`). The 24 FAISS chunks were
all page-annotated. The run used the fixture's two-dimensional encoder, 40-character fixed
chunks with zero overlap, flat retrieval, k=8, one graph hop, exact span identity, and graph
weight 0.75. It used 256 resamples with seed 13, 95% intervals, and an MDE of 0.25.
The noise floor used 64 replicates and jitter of 0.000001. `ppr` was unavailable.
Both comparison reports matched byte for byte. In a separate traversal check, a question
linked only to the citing section reached the grid at rank 12 in one hop. At zero hops the grid
was absent.

Both graph lanes gave the same primary reading against vector retrieval.

| Slice (items) | Vector all spans@8 | Graph and fused all spans@8 | Delta (95% interval) | Wins/losses/ties |
| --- | ---: | ---: | --- | --- |
| All (12) | 0.50 | 1.00 | +0.50 [+0.167, +0.750] | 6/0/6 |
| Table evidence (6) | 0.00 | 1.00 | +1.00 [+1.00, +1.00] | 6/0/0 |
| Text only (6) | 1.00 | 1.00 | 0.00 [0.00, 0.00] | 0/0/6 |

Vector retrieval found one required span on every table item. The graph and fused lanes
also reached the grid. Both table deltas clear the six-discordance evidence gate. The
text-only result tied on every item and is inconclusive. The overall result separates
for the planted effect, with an estimated 35 items needed to resolve 0.25 at the overall
variance and discordance rate. The repeated questions exercise retrieval and reporting.
The release gold set supplies the independent questions for book-level inference.

`tests/llb/rag/test_book_reference_graph.py` pins exact offsets, the cross-section table hop,
the equation body and index term, unresolved-cue exclusion, store and report replay, and
refusal of malformed references, stale graph inputs, and unverified gold. A fabricated edge,
changed bytes on identical inputs, missing grid hit, or different paired ledger would break
this reading. The release comparison follows human gold verification.
