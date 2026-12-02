"""`llb book-ocr`: the book-ocr library's own commands, mounted on the benchmark CLI.

Every subcommand is the library's; nothing is reimplemented here. The one thing this mount adds is
this project's data root: the library resolves a relative `DATA_DIR` against the working
directory, the benchmark against its project root and `.env`, so the callback hands the library
the benchmark's absolute root before any subcommand runs.
"""

import os

from book_ocr.cli import book_app

from llb.cli.app import app
from llb.core import env
from llb.core.paths import resolve_data_dir


def _benchmark_data_dir() -> None:
    # Runs, survey environments, and engine caches land under the benchmark DATA_DIR.
    os.environ[env.DATA_DIR] = str(resolve_data_dir())


app.add_typer(book_app, name="book-ocr", callback=_benchmark_data_dir, help=book_app.info.help)
