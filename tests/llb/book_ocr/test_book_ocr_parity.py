"""`llb book-ocr` and the standalone `book-ocr` produce the same recovery from the same scan.

The benchmark mounts the library's command; this pins that the mount adds nothing but its data
root. One planted synthetic book goes through run, review queue, structure, render, validate, and
project on both command paths, and every byte of the run, the vault, and the corpus must agree --
artifact ids, page provenance, review markers -- except the fields that name where and when a run
happened, which are listed here and nowhere else.

The planted engines reach both paths the way the library supports for a mounted command: a parent
callback hands the invocation its stage registry (`book_ocr.cli.context.set_stage_registry`).
The same parent wraps both apps, so any difference comes from the benchmark's mount.
"""

import json
import os
from pathlib import Path

import pytest
import typer
from book_ocr.cli import book_app
from book_ocr.cli.context import set_stage_registry
from book_ocr.contracts.markers import MARKER_PREFIX
from book_ocr.testing.synthetic_book import make_registry, stage_specs, write_scan
from typer.testing import CliRunner

from llb.cli import app as benchmark_app
from llb.core import env

_RUNNER = CliRunner()
# What names where and when one run happened, and nothing else: the wall clock, and the absolute
# run directory. The run id is replaced wherever it appears, so a file that carries it still
# compares on everything around it.
_WALL_CLOCK = frozenset({"created_at", "duration_s", "ts", "capture_time", "run_dir"})
_RUN_ID = b"<run-id>"
_BENCHMARK = ("llb", "book-ocr")
_LIBRARY = ("book-ocr",)


def _driver() -> typer.Typer:
    """Both command paths under one parent that supplies the planted engines."""
    registry = make_registry(kill=False)
    driver = typer.Typer()

    @driver.callback()
    def supply_registry(ctx: typer.Context) -> None:
        set_stage_registry(ctx, registry)

    driver.add_typer(benchmark_app, name="llb")
    driver.add_typer(book_app, name="book-ocr")
    return driver


def _publish(command: tuple[str, ...], scan: Path, root: Path) -> Path:
    driver = _driver()

    def invoke(*args: str | Path) -> None:
        result = _RUNNER.invoke(driver, [*command, *(str(arg) for arg in args)])
        assert result.exit_code == 0, (command, args, result.output, result.exception)

    root.mkdir(parents=True)
    config = root / "book.json"
    config.write_text(json.dumps({"stages": [spec.model_dump() for spec in stage_specs()]}))
    invoke("run", scan, "--out-dir", root / "runs", "--config", config)
    (run,) = (root / "runs").iterdir()
    invoke("review-queue", "build", run)
    invoke("structure", run)
    invoke("render", run, "--output", root / "vault", "--slug", "scan")
    invoke("validate", root / "vault", "--run", run)
    invoke(
        "project",
        run,
        "--out",
        root / "corpus",
        "--licence",
        "redistributable",
        "--language",
        "en",
        "--slug",
        "scan",
    )
    return root


def _tree(root: Path, run_id: bytes) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            name = path.relative_to(root).as_posix().replace(run_id.decode(), "<run-id>")
            found[name] = _scrubbed(path, path.read_bytes().replace(run_id, _RUN_ID))
    return found


def _scrubbed(path: Path, data: bytes) -> bytes:
    if path.suffix == ".json":
        return json.dumps(_drop_wall_clock(json.loads(data)), sort_keys=True).encode()
    if path.suffix == ".jsonl":
        rows = (_drop_wall_clock(json.loads(line)) for line in data.splitlines() if line)
        return b"\n".join(json.dumps(row, sort_keys=True).encode() for row in rows)
    return data


def _drop_wall_clock(value: object) -> object:
    if isinstance(value, dict):
        return {k: _drop_wall_clock(v) for k, v in value.items() if k not in _WALL_CLOCK}
    if isinstance(value, list):
        return [_drop_wall_clock(item) for item in value]
    return value


def _published(root: Path) -> dict[str, bytes]:
    (run,) = (root / "runs").iterdir()
    run_id = json.loads((run / "config.json").read_bytes())["run_id"].encode()
    return {
        f"{part}/{name}": data
        for part, base in (("run", run), ("vault", root / "vault"), ("corpus", root / "corpus"))
        for name, data in _tree(base, run_id).items()
    }


def test_both_command_paths_recover_the_same_book(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "benchmark-data"
    monkeypatch.setenv(env.DATA_DIR, str(data_root))
    scan = write_scan(tmp_path / "library" / "scan.pdf")
    benchmark = _published(_publish(_BENCHMARK, scan, tmp_path / "benchmark"))
    # The mount's one addition: the library now resolves the benchmark's absolute data root.
    assert os.environ[env.DATA_DIR] == str(data_root)
    library = _published(_publish(_LIBRARY, scan, tmp_path / "library-cli"))
    assert benchmark.keys() == library.keys()
    assert [name for name in benchmark if benchmark[name] != library[name]] == []
    corpus = [name for name in benchmark if name.startswith("corpus/") and name.endswith(".md")]
    assert corpus and any(MARKER_PREFIX.encode() in benchmark[name] for name in corpus)
    assert any(name.endswith(".citations.json") for name in benchmark)
    assert any(name.endswith(".references.json") for name in benchmark)
