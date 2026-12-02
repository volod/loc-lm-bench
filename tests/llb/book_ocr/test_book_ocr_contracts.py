"""The files book-ocr writes for this project agree with the contracts this project reads them by.

The benchmark owns the page-citation sidecar, the governance sidecar, the redistribution classes,
and which marker reasons refuse a gold span; the library writes the first three and the marker
token. A drift on either side fails here rather than as a missing page or an admitted marker.
"""

from pathlib import Path

from book_ocr.contracts import projection
from book_ocr.contracts.markers import MARKER, MARKER_REASONS, marker_token
from book_ocr.project.build import project_corpus
from book_ocr.testing.project_sample import sample_run

from llb.core.contracts.data_prep.corpus import PdfCitations, PdfPageCitationRecord
from llb.goldset.markers import REFUSED_MARKER_REASONS, marker_overlap
from llb.prep.corpus.governance import SOURCE_METADATA_SUFFIX
from llb.prep.corpus.redistribution import REDISTRIBUTION_CLASSES
from llb.prep.pdf.model import PDF_CITATION_SUFFIX


def test_sidecar_names_licence_classes_and_marker_reasons_agree() -> None:
    assert projection.SOURCE_METADATA_SUFFIX == SOURCE_METADATA_SUFFIX
    assert projection.CITATION_SUFFIX == PDF_CITATION_SUFFIX
    assert projection.REDISTRIBUTION_CLASSES == REDISTRIBUTION_CLASSES
    assert REFUSED_MARKER_REASONS <= set(MARKER_REASONS)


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
