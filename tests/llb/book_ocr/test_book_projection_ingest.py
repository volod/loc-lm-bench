"""A projected book enters this project's corpus like any other document, and keeps its limits.

Ingest is idempotent and gives every chunk its PDF pages; a gold span over an unresolved marker is
refused and one over adopted text is not, also after a reviewer revision; a local-only book never
leaves through the fine-tune export; and removing a document takes its reference sidecar with it.
"""

import json
import shutil
from pathlib import Path

import pytest
from book_ocr.contracts.markers import MARKER_PREFIX
from book_ocr.recovery.publication.projection.build import project_corpus
from book_ocr.testing.project_sample import admit_page_two, sample_run

from llb.finetune.dataset import export_finetune_set
from llb.goldset.schema import GoldItem, SourceSpan, dump_goldset
from llb.goldset.validate import validate_items
from llb.prep.corpus.fingerprints import corpus_doc_fingerprints
from llb.prep.corpus.ingest import ingest_corpus
from llb.prep.corpus.redistribution import RedistributionRefused
from llb.rag.chunking.corpus import chunk_corpus
from llb.rag.page_metadata import annotate_page_metadata

_UNRESOLVED = f"{MARKER_PREFIX}unresolved:"


def _docs(root: Path) -> list[Path]:
    return sorted(path for path in root.glob("book-*.md") if path.is_file())


def _item(doc_id: str, phrase: str, corpus: Path) -> GoldItem:
    text = (corpus / doc_id).read_text(encoding="utf-8")
    start = text.index(phrase)
    return GoldItem(
        id="span-" + doc_id[:12],
        lang="en",
        question="What does the section say?",
        reference_answer=phrase,
        source_doc_id=doc_id,
        source_spans=[
            SourceSpan(doc_id=doc_id, char_start=start, char_end=start + len(phrase), text=phrase)
        ],
        provenance="human-authored",
        verified=True,
        split="tuning",
    )


def _marker_token(text: str) -> str:
    start = text.index(_UNRESOLVED)
    return text[start : text.index("}}", start) + 2]


def test_ingest_is_idempotent_and_a_revision_keeps_the_marker_refusal(tmp_path: Path) -> None:
    run = sample_run(tmp_path)
    out = tmp_path / "corpus"
    project_corpus(run, out, "redistributable", language="en")
    staged = tmp_path / "staged"
    ingest_corpus(out, staged)
    fingerprints = corpus_doc_fingerprints(staged)
    ingest_corpus(out, staged)
    assert corpus_doc_fingerprints(staged) == fingerprints
    records = chunk_corpus(staged, "fixed", 180, 0)
    annotate_page_metadata(records, staged)
    assert records
    assert all(record["metadata"].get("pages") for record in records)
    marked = next(path for path in _docs(out) if _UNRESOLVED in path.read_text())
    admit_page_two(run)
    assert project_corpus(run, out, "redistributable", language="en").revisions == 1
    ingested = tmp_path / "revised"
    ingest_corpus(out, ingested)
    assert (ingested / marked.name).is_file()
    good = _item(marked.name, "TOK-BODY-SEC", ingested)
    assert validate_items([good], ingested)["errors"] == []
    token = _marker_token(marked.read_text(encoding="utf-8"))
    refused = validate_items([_item(marked.name, token, ingested)], ingested)
    assert any("unresolved marker" in error for error in refused["errors"])


def test_a_local_only_book_is_refused_by_the_export(tmp_path: Path) -> None:
    out = tmp_path / "local"
    project_corpus(sample_run(tmp_path), out, "local-only", language="en")
    staged = tmp_path / "staged"
    ingest_corpus(out, staged)
    doc = next(path.name for path in _docs(staged) if "TOK-BODY-SEC" in path.read_text())
    reference = staged / f"{doc}.references.json"
    assert reference.read_bytes() == (out / reference.name).read_bytes()
    gold = tmp_path / "gold.jsonl"
    dump_goldset([_item(doc, "TOK-BODY-SEC", staged)], gold)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps({"run_id": "export", "config": {"corpus_root": str(staged)}}) + "\n",
        encoding="utf-8",
    )
    (bundle / "scores.jsonl").write_text(
        json.dumps({"item_id": "span-" + doc[:12], "objective_score": 1.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RedistributionRefused, match=doc) as raised:
        export_finetune_set(
            run_dir=bundle, goldset_path=gold, out_dir=tmp_path / "export", corpus_root=staged
        )
    assert "local-only" in str(raised.value)
    assert not (tmp_path / "export").exists()
    assert reference.is_file()


def test_a_removed_document_takes_its_reference_sidecar(tmp_path: Path) -> None:
    out = tmp_path / "corpus"
    project_corpus(sample_run(tmp_path), out, "redistributable", language="en")
    staged = tmp_path / "staged"
    ingest_corpus(out, staged)
    victim = next(iter(_docs(staged)))
    sidecar = staged / f"{victim.name}.references.json"
    citation = staged / f"{victim.stem}.citations.json"
    assert sidecar.is_file() and citation.is_file()
    slim = tmp_path / "slim"
    shutil.copytree(out, slim)
    (slim / victim.name).unlink()
    removed = ingest_corpus(slim, staged)
    assert victim.name in removed.removed_sources
    assert not victim.exists()
    assert not sidecar.exists()
    assert not citation.exists()
    kept = _docs(staged)
    assert kept
    assert all((staged / f"{path.name}.references.json").is_file() for path in kept)
