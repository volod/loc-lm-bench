"""The files book-ocr writes for this project agree with the contracts this project reads them by.

The benchmark owns the page-citation sidecar, the governance sidecar, the redistribution classes,
and which marker reasons refuse a gold span; the library writes the first three and the marker
token. A drift on either side fails here rather than as a missing page or an admitted marker.
"""

import json
from pathlib import Path

import pytest
from book_ocr.contracts import projection
from book_ocr.contracts.catalog import schema_exports
from book_ocr.contracts.markers import MARKER, MARKER_REASONS, marker_token
from book_ocr.contracts.references import (
    REFERENCES_SCHEMA_ID,
    REFERENCES_SCHEMA_VERSION,
    BookReferences,
)
from book_ocr.recovery.publication.projection.build import project_corpus
from book_ocr.testing.project_sample import sample_run

from llb.artifacts.bundles import corpus_bundle_manifest, read_bundle
from llb.artifacts.errors import DatasetReadError
from llb.artifacts.generation import generated_exports, schema_relative_path
from llb.core.contracts.data_prep.corpus import PdfCitations, PdfPageCitationRecord
from llb.goldset.markers import (
    ADMITTED_MARKER_REASONS,
    REFUSED_MARKER_REASONS,
    marker_overlap,
    sidecar_marker_overlap,
)
from llb.prep.corpus.governance import SOURCE_METADATA_SUFFIX
from llb.prep.corpus.ingest import ingest_corpus
from llb.prep.corpus.redistribution import REDISTRIBUTION_CLASSES
from llb.prep.pdf.model import PDF_CITATION_SUFFIX


def test_sidecar_names_licence_classes_and_marker_reasons_agree() -> None:
    assert projection.SOURCE_METADATA_SUFFIX == SOURCE_METADATA_SUFFIX
    assert projection.CITATION_SUFFIX == PDF_CITATION_SUFFIX
    assert projection.REDISTRIBUTION_CLASSES == REDISTRIBUTION_CLASSES
    # Every reason the library writes has an explicit decision here; a new one fails this test
    # (and, until decided, refuses a gold span at run time).
    assert REFUSED_MARKER_REASONS | ADMITTED_MARKER_REASONS == set(MARKER_REASONS)
    assert not REFUSED_MARKER_REASONS & ADMITTED_MARKER_REASONS


def test_the_citation_sidecar_has_the_pdf_lane_fields() -> None:
    assert set(projection.PdfCitations.model_fields) == set(PdfCitations.model_fields)
    assert set(projection.PdfPageCitationRecord.model_fields) == set(
        PdfPageCitationRecord.model_fields
    )


def test_a_projected_sidecar_validates_as_this_projects_citations(tmp_path: Path) -> None:
    out = tmp_path / "corpus"
    project_corpus(sample_run(tmp_path), out, "redistributable", language="en")
    sidecars = sorted(out.glob(f"*{PDF_CITATION_SUFFIX}"))
    assert sidecars
    for path in sidecars:
        record = PdfCitations.model_validate_json(path.read_text(encoding="utf-8"))
        assert record.pages and record.doc_id == path.name.replace(PDF_CITATION_SUFFIX, ".md")


def test_refused_reasons_refuse_and_a_blank_page_does_not() -> None:
    omission = marker_token("omission", "p0003-r0000", 0, 0)
    failed = marker_token("page-failed", "p0005", 0, 0)
    blank = marker_token("blank", "p0004", 0, 0)
    assert all(MARKER.fullmatch(token) for token in (omission, failed, blank))
    assert marker_overlap(omission, 0, len(omission)) == omission
    assert marker_overlap(failed, 0, len(failed)) == failed
    assert marker_overlap(blank, 0, len(blank)) is None


def test_the_registered_references_family_is_the_librarys_published_schema() -> None:
    # The registry holds the library's family under the library's id; its export must be the
    # schema the library publishes, byte for byte, or one of the two readers has drifted.
    relative = schema_relative_path(REFERENCES_SCHEMA_ID, REFERENCES_SCHEMA_VERSION)
    assert generated_exports()[relative] == schema_exports()[relative]


def test_a_staged_projection_reads_every_sidecar_through_the_registry(tmp_path: Path) -> None:
    out = tmp_path / "corpus"
    project_corpus(sample_run(tmp_path), out, "local-only", language="en")
    staged = tmp_path / "staged"
    ingest_corpus(out, staged)
    manifest = corpus_bundle_manifest(staged)
    members = read_bundle(staged, manifest)
    citations = [name for name in members if name.startswith("citations-")]
    references = [name for name in members if name.startswith("references-")]
    assert citations and len(citations) == len(references)
    assert all(
        isinstance(record, BookReferences) and record.schema_id == REFERENCES_SCHEMA_ID
        for name in references
        for record in members[name]
    )


def test_a_reason_this_project_never_decided_refuses_a_gold_span(tmp_path: Path) -> None:
    # A library release may add a reason; until this project admits it, it is not evidence.
    unknown = "unknown-new-reason"
    doc = tmp_path / "doc.md"
    doc.write_text("x", encoding="utf-8")
    marker = {"reason": unknown, "block_id": "p0001-b0000", "char_start": 0, "char_end": 1}
    sidecar = doc.with_suffix(PDF_CITATION_SUFFIX)
    sidecar.write_text(json.dumps({"pages": [{"blocks": [{"markers": [marker]}]}]}))
    assert sidecar_marker_overlap(tmp_path, "doc.md", 0, 1) == f"p0001-b0000 {unknown}"
    marker["reason"] = "low-confidence"
    sidecar.write_text(json.dumps({"pages": [{"blocks": [{"markers": [marker]}]}]}))
    assert sidecar_marker_overlap(tmp_path, "doc.md", 0, 1) is None


def test_a_sidecar_with_the_extraction_era_id_is_refused(tmp_path: Path) -> None:
    # Neither side keeps an alias for the ids the library renamed before its first release: a
    # corpus staged under the old pin is re-projected, never read as if it were current.
    out = tmp_path / "corpus"
    project_corpus(sample_run(tmp_path), out, "local-only", language="en")
    staged = tmp_path / "staged"
    ingest_corpus(out, staged)
    sidecar = next(staged.glob(f"*{projection.REFERENCE_SIDECAR_SUFFIX}"))
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    record["schema_id"] = "llb.book-references"
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(DatasetReadError, match=REFERENCES_SCHEMA_ID):
        read_bundle(staged, corpus_bundle_manifest(staged))
