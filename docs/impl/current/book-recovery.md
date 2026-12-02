# Scanned Book Recovery

Scanned technical books enter this benchmark through the separately developed
[book-ocr](https://github.com/volod/book-ocr) library: it recovers a scan into a reading vault and a
page-cited corpus projection, and this project ingests that projection, holds its gold items to the
same verification gate as any other corpus, and reads retrieval and the book's printed-reference
graph over it. The contract is [Scanned book recovery](../../design/spec.md#scanned-book-recovery);
the capability is `planned` in the [registry](../../design/spec.md#capability-registry), and its
remaining work is in [the plan](../plan.md).

How the library recovers a book -- stages, ledgers, review, structure, the vault, the projection,
scoring, the tool survey -- is documented in that repository: its
[book recovery area](https://github.com/volod/book-ocr/blob/main/docs/impl/current/book-recovery.md)
and [usage guide](https://github.com/volod/book-ocr/blob/main/docs/guide/usage.md). Running it
from this checkout is the [book-ocr guide](../../guides/data-prep/book-ocr.md).

| Page | What it answers |
| --- | --- |
| [Library dependency](book-recovery/library-dependency.md) | How the library is installed and pinned, `llb book-ocr` as a mount of its command, the data root it is given, the review workbench adapter, and the parity and contract tests that hold the seam |
| [Book corpus projection](book-recovery/corpus-projection.md) | Ingesting a projected book, page provenance on every chunk, the gold-span marker refusal, the `local-only` egress refusal, and the paired retrieval and printed-reference graph readings |
