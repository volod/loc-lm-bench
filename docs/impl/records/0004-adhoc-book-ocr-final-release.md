# 0004 -- Book-ocr final release

## Work contract

Pin the published book-ocr v1.0.0, migrate its Python and mounted CLI interfaces, then
verify the book seams and the mounted and standalone six-page pilot.

## Implementation

Pin `v1.0.0` at `a245dc9`, and resolve kn-ontology transitively at `c14010b`. The lock
generator rewrote resolution markers without changing other package versions. Migrate seven
moved recovery module paths, bind the Make target and parity test to `review-queue build`, and
regenerate the artifact registry and catalog from the upstream `1.1.0` references model.

## Acceptance evidence

The [final release verification](../current/book-recovery/library-dependency.md#final-release-verification)
records the six-page GPU and package comparisons. The 19 book seam tests passed, including
the mounted parity test and the references schema comparison. The data-prep registry initially
failed when the upgraded references family had no default version for records missing one.
It retains that default at the published schema version. The focused registry suite passed.

The final projection exposes both the section heading and its contents listing in distinct
documents. The graph fixture now selects the actual Markdown heading as evidence. Previously
it could select the contents entry, which gave the vector lane credit for a different span.
This preserves the text-only control and the measured table improvement in the comparison.

The mounted corpus ingested all seven documents. The staged bundle validated seven
`book-ocr.references` `1.1.0` records and seven shared page-citation records.

`make ci` passed 4,998 tests with 2 skips and 50 deselected by the normal selection.
`make lint-md` passed. The plan remains at 62 tasks. The owner will commit the tested changes.
