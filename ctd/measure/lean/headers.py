"""Each Mathlib declaration's keyword, ``simp`` attribute and names in its statement, and the commits that last changed its lines.

Paper: Methods, "Association between compression debt and being called" (a theorem's role; theorems unchanged since entry, by
``git blame`` following moved lines). Spans: ``ilean``."""

import bisect
import logging
import re
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pandas as pd

from ctd import records, tables
from ctd.measure.lean.compile import MATHLIB, git, library_directory
from ctd.measure.lean.ilean import WORKERS, parse_module
from ctd.measure.lean.syntax import extract_header_info, strip_comments
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

LOOKBACK = 4000  # characters before a declaration's range searched for its attributes, for ranges that leave them out
BLAME_LINE = re.compile(r"(?m)^([0-9a-f]{40}) \d+ (\d+)")
_blame_at: tuple[Path, str] | None = None  # (repository, commit) whose blame a worker adds


def _init(blame_at: tuple[Path, str] | None) -> None:
    global _blame_at
    _blame_at = blame_at


def read_module(ilean: Path, source: Path) -> list[dict[str, Any]]:
    """Keyword, simp attribute, names written in the statement, and first and last line of every declaration of a module."""
    declarations, _, _ = parse_module(ilean, source)
    code = strip_comments(source.read_text(encoding="utf-8", errors="replace"))
    starts = [0, *(m.end() for m in re.finditer("\n", code))]
    rows = []
    for name, x in declarations.items():
        head, name_end, _, end = x.span
        keyword, simp = extract_header_info(code[max(0, head - LOOKBACK) : head], code[head:name_end])
        first, last = (bisect.bisect_right(starts, k) - 1 for k in (name_end, max(end - 1, name_end)))
        rows.append(dict(name=name, keyword=keyword, simp=simp, statement_names=len(x.sref), first_line=first, last_line=last))
    return rows


def blame(repository: Path, commit: str, path: str) -> dict[int, str]:
    """0-based line -> the commit that last changed it at ``commit``, following lines moved or copied from other files."""
    out = git(repository, "blame", "-M", "-C", "--porcelain", commit, "--", path)
    return {int(line) - 1: sha for sha, line in BLAME_LINE.findall(out)}


def _module(job: tuple[Path, Path, str]) -> list[dict[str, Any]]:
    ilean, source, path = job
    rows = read_module(ilean, source)
    if _blame_at is not None:
        lines = blame(*_blame_at, path)
        for r in rows:  # git blame reports no commit for some lines; those lines are left out
            r["name_commit"] = lines.get(r["first_line"])
            r["line_commits"] = sorted({lines[k] for k in range(r["first_line"], r["last_line"] + 1) if k in lines})
    return rows


def read(ilean_root: Path, source_root: Path, prefix: str, blame_at: tuple[Path, str] | None = None) -> pd.DataFrame:
    """Declarations of the compiled modules under ``source_root/prefix`` (the first module wins a name), blame at ``blame_at``."""
    files = [f.relative_to(source_root) for f in sorted((source_root / prefix).rglob("*.lean"))]
    jobs = [(ilean_root / f.with_suffix(".ilean"), source_root / f, f.as_posix()) for f in files]
    with Pool(WORKERS, initializer=_init, initargs=(blame_at,)) as pool:
        rows = [row for r in pool.imap(_module, [j for j in jobs if j[0].exists()], chunksize=8) for row in r]
    return pd.DataFrame(rows).drop_duplicates("name")


def mathlib(work: Workdir) -> None:
    """Headers and blame of every Mathlib declaration at the measured commit (the checkout has the whole history)."""
    checkout = work.lean / MATHLIB
    frame = read(library_directory(checkout), checkout, "Mathlib", (checkout, records.sources(work)["mathlib"]["commit"]))
    tables.write(tables.DECLARATION_HEADERS, frame.reindex(columns=tables.DECLARATION_HEADERS.column_names), work.tables)
    tables.write(tables.MATHLIB_BLAME, frame.reindex(columns=tables.MATHLIB_BLAME.column_names), work.tables)
    logger.info("mathlib: %d declaration headers", len(frame))
