"""How each declaration is introduced in its source, and which commits last changed its lines.

Paper: Methods, "Association between compression debt and being called" (the role of a theorem: a simplification lemma,
the keyword ``lemma``, an instance, the names written in its statement; the theorems whose lines have not changed since
the commit that introduced them, from ``git blame`` at the measured commit; supporting lemmas taken from the last commit
that changed the line with a theorem's name) and Supplementary Appendix H (the definitions that a statement of the OpenAI
release uses: declarations introduced by a definition keyword).

Declarations and their spans are those of ``ilean.parse_module``, the same reading as the written lengths.
"""

from __future__ import annotations

import bisect
import logging
import re
import subprocess
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from ctd import tables
from ctd.measure.lean.ilean import parse_module
from ctd.measure.lean.tokens import strip_comments

logger = logging.getLogger(__name__)

WORKERS = 8
KEYWORD = re.compile(r"\b(theorem|lemma|instance|def|abbrev|structure|class|inductive|opaque|irreducible_def|alias|example)\b")
ATTRIBUTES = re.compile(r"@\[((?:[^\[\]]|\[[^\]]*\])*)\]\s*$")
MODIFIERS = re.compile(r"(?:\b(?:private|protected|noncomputable|nonrec|partial|unsafe|scoped|public|meta)\s+)*$")
SIMP = re.compile(r"(^|[\s,])simp\b(?!s)")
LOOKBACK = 4000  # characters before a declaration's name searched for its keyword


def header(code: str, name_end: int) -> tuple[str, list[str]]:
    """The keyword nearest before a declaration's name and the attribute blocks right before that keyword.

    ``code`` is the comment-free source and ``name_end`` the position after the declaration's name. Modifiers such as
    ``private`` between the attributes and the keyword are skipped. An ``attribute [simp]`` written elsewhere in the file
    does not count.
    """
    head = code[max(0, name_end - LOOKBACK) : name_end]
    keywords = list(KEYWORD.finditer(head))
    if not keywords:
        return "", []
    before = head[: keywords[-1].start()]
    before = before[: MODIFIERS.search(before).start()].rstrip()
    attributes = []
    while m := ATTRIBUTES.search(before):
        attributes.append(m.group(1))
        before = before[: m.start()].rstrip()
    return keywords[-1].group(1), attributes


def read_module(ilean: Path, source: Path) -> list[dict]:
    """Keyword, simp attribute, names written in the statement and the lines of every declaration of one module."""
    declarations, _ = parse_module(str(ilean), str(source), include_tokens=True)
    text = source.read_text(encoding="utf-8", errors="replace")
    code = strip_comments(text)
    starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
    line = lambda offset: bisect.bisect_right(starts, offset) - 1  # noqa: E731
    rows = []
    for name, x in declarations.items():
        name_end, _, end = x["source_span"]
        keyword, attributes = header(code, name_end)
        rows.append(
            {
                "name": name,
                "keyword": keyword,
                "simp": any(SIMP.search(a) for a in attributes),
                "statement_names": len(x["sref"]),
                "first_line": line(name_end),
                "last_line": line(max(end - 1, name_end)),
            }
        )
    return rows


def blame(repository: Path, commit: str, path: str) -> dict[int, str]:
    """0-based line -> commit that last changed it, at ``commit``."""
    out = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(repository), "blame", "--porcelain", commit, "--", path],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    ).stdout
    lines = {}
    for row in out.split("\n"):
        p = row.split(" ")
        if len(p) >= 3 and len(p[0]) == 40 and p[1].isdigit() and p[2].isdigit():
            lines[int(p[2]) - 1] = p[0]
    return lines


def _module(job: tuple[Path, Path, Path | None, str | None, str]) -> list[dict]:
    ilean, source, repository, commit, path = job
    rows = read_module(ilean, source)
    if repository is not None and commit is not None:
        lines = blame(repository, commit, path)
        for r in rows:  # git blame reports no commit for some lines; those lines are left out
            r["name_commit"] = lines.get(r["first_line"])
            r["line_commits"] = sorted({lines[k] for k in range(r["first_line"], r["last_line"] + 1) if k in lines})
    return rows


def read(ilean_root: Path, source_root: Path, prefix: str, repository: Path | None = None, commit: str | None = None):
    """Every declaration of the modules under ``source_root/prefix`` that have a compiled index; blame when given a commit."""
    jobs = []
    for source in sorted((source_root / prefix).rglob("*.lean")):
        relative = source.relative_to(source_root)
        ilean = ilean_root / relative.with_suffix(".ilean")
        if ilean.exists():
            jobs.append((ilean, source, repository, commit, relative.as_posix()))
    rows = []
    with Pool(WORKERS) as pool:
        for i, r in enumerate(pool.imap(_module, jobs, chunksize=8)):
            rows += r
            if i % 1000 == 0:
                logger.info("read %d of %d modules", i, len(jobs))
    frame = pd.DataFrame(rows)
    return frame.drop_duplicates("name")  # a name declared in two modules: the first module in path order


def write_headers(work, library: str, frame: pd.DataFrame) -> None:
    rows = frame.assign(library=library)[tables.DECLARATION_HEADERS.column_names]
    tables.replace_library(tables.DECLARATION_HEADERS, rows, work.tables)
    logger.info("%s: %d declaration headers", library, len(rows))


def mathlib(work, ilean_root: Path, checkout: Path, commit: str) -> None:
    """Headers and blame of every Mathlib declaration at the measured commit (the checkout has the whole history)."""
    frame = read(ilean_root, checkout, "Mathlib", checkout, commit)
    write_headers(work, "mathlib", frame)
    tables.write(tables.MATHLIB_BLAME, frame[tables.MATHLIB_BLAME.column_names], work.tables)


def openai(work, ilean_root: Path, sources: Path) -> None:
    """Headers of every declaration of the compiled OpenAI release."""
    write_headers(work, "openai", read(ilean_root, sources, "OAI"))
