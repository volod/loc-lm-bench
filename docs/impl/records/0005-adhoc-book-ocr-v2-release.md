# 0005 -- Book-ocr 2.0.0 release

## Work contract

Direct request: bump the book-ocr pin to the published
[`v2.0.0` release](https://github.com/volod/book-ocr/releases/tag/v2.0.0). The release notes'
consumer checks for this project: re-pin book-ocr, and kn-ontology wherever it is named
directly. Update any path that assumes the vault under `<run>/book/`, and any check that compares
corpus filenames or offsets. Run the book seam tests and mounted parity, then compare both CLI
runs and packages on the frozen six-page pilot.

## Implementation and decisions

- **Pin.** `[tool.uv.sources]` names `v2.0.0`. `make lock-book-ocr` resolved book-ocr to
  `258e8fe` and kn-ontology transitively to its `v2.0.0` tag at `056df3d`, and added
  `anyascii` 0.3.3. It moved no other package. This project never imports `kn_ontology`, so it
  names no kn-ontology reference.
- **Cited-corpus reader** (`src/llb/rag/cited_corpus.py`). A 2.0.0 projected document opens with
  front matter, held by its first cited page's character span. That page's `text_start` is
  `diagnostics.text_start`. The projection partition check now checks the character spans
  partition the file, with each page's text running from its span start, or from the
  diagnostic on the first page, to its span end. A missing diagnostic reads as `0`, so a 1.0.0
  projection still passes. Without this change, every 2.0.0 projection was refused with
  `projected page citations must partition the text`, and the printed-reference graph could
  not build.
- **Synthetic ingest test.** The front matter shifted the planted column sentence across a
  180-character fixed-chunk boundary, so the lexical probe for `constraint` found no chunk. The
  test's chunks now overlap by 60 characters. That is longer than the sentence, so one chunk
  holds it wherever the projection puts it.
- **Graph fixture.** The front matter's title also names the section, so the first occurrence
  of `1.1 Orbit Window` moved from the printed heading into the front matter. The text-only
  gold span is now anchored at the Markdown heading line that the fixture's regex matches
  (`source_span(..., after=...)`). With the old anchor, the text control read graph -1.0
  against vector, because only the vector lane can retrieve front-matter text.
- **Vault folder.** Nothing in this project assumed `<run>/book/`. The Make targets and the
  parity test pass an explicit output.

## Acceptance evidence

Status: `open`. Only the GPU pilot gate below remains.

- **Book seam tests.** On 2026-12-15, on the GeForce RTX 5050 Laptop host, CPU only, the 29
  test files that touch book-ocr, the cited corpus, or the book graph passed. That includes
  mounted parity (`test_book_ocr_parity.py`), the references schema comparison
  (`test_book_ocr_contracts.py`), and the paired graph reading: the technical slice improved
  by +1.0 and the text-only control tied at 0.0. Before the fixes, four failed: synthetic
  ingest and three book-graph tests.
- **`make ci`** on the resulting tree passed: 4,998 tests passed, 2 skipped, and 50 were
  deselected by the normal selection.
- **`make lint-md`** passed, with 0 broken links and 0 record-name findings.
- **Frozen six-page pilot (open).** The mounted and standalone runs and packages on PDF pages
  18, 131, 258, 768, 963, and 1006 did not run. This host's `DATA_DIR` holds neither the
  handbook scan nor the MinerU engine environment. Run it on a host that has both, as in the
  [final release verification](../current/book-recovery/library-dependency.md#final-release-verification).
  Expect 2.0.0 differences: corpus filenames and offsets, the vault folder, and a 2.1.0
  package with two identity members. Parity still means byte identity apart from the run id,
  the wall clock, and reuse counts.

## Handoff

The pilot gate above has no plan task. The plan stays at 62 tasks, and no capability moved.
