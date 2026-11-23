"""Mathlib's git history: the commit that introduced each declaration, its time, pull request and authors.

Paper: Methods, "Calls by each group of authors" (calls by other Mathlib contributors, AI-assisted commits, entry dates).
Declarations are matched to commits by file path and short name. A declaration that one commit removes and adds again
under the same short name was moved and keeps its original date; a file rename carries its declarations along.
"""

from __future__ import annotations

import collections
import json
import logging
import re
import subprocess
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

KEYWORD = (
    r"(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|nonrec|partial|unsafe|scoped|public)\s+)*"
    r"(theorem|lemma|def|abbrev|instance|structure|class|inductive|opaque|axiom|irreducible_def)\s+([^\s:({\[⦃]+)"
)
ADDED, REMOVED = re.compile(r"^\+" + KEYWORD), re.compile(r"^-" + KEYWORD)
PULL_REQUEST = re.compile(r"\(#(\d+)\)\s*$")
COMMIT_TYPE = re.compile(r"^(?:\[Merged by Bors\] - )?(\w+)")
CO_AUTHOR = re.compile(r"^Co-authored-by:\s*(.+?)\s*<([^>]*)>", re.I | re.M)


def introductions(repo: Path, rev: str) -> dict[tuple[str, str], tuple[int, int | None, str, str]]:
    """(file path, short name) -> (commit time, pull request, 10-character hash, commit type) of the first commit.

    A declaration that a commit adds to one file under a short name that the same commit removes from another file was
    moved: it keeps the introduction it had in the file it was removed from. When the commit removes that short name from
    several files, it keeps the earliest of their introductions (then the smallest path).
    """
    git = ["git", "-c", "safe.directory=*", "-C", str(repo)]
    log = subprocess.Popen(
        [
            *git,
            "log",
            rev,
            "--reverse",
            "-p",
            "-M",
            "--first-parent",
            "--no-color",
            "--format=@@@COMMIT %H %ct %s",
            "--",
            "Mathlib",
        ],
        stdout=subprocess.PIPE,
        text=True,
        errors="replace",
        bufsize=1 << 20,
    )
    first: dict = {}
    current = path = old_path = renamed_from = None
    header = False  # inside a file's diff header, where the "--- a/" and "+++ b/" lines name its old and new path
    added: list = []
    removed: dict[str, set[str]] = collections.defaultdict(set)  # short name -> files of this commit that remove it
    count = moved = 0

    def flush() -> None:
        nonlocal moved
        for p, s in added:
            if (p, s) in first:
                continue
            source = [q for q in removed.get(s, ()) if (q, s) in first]
            if source:
                pick = min(source, key=lambda q: (first[(q, s)][0], q))
                first[(p, s)] = first[(pick, s)]
                moved += 1
                continue
            first[(p, s)] = current

    assert log.stdout is not None
    for line in log.stdout:
        if line.startswith("@@@COMMIT "):
            if current:
                flush()
            _, sha, ts, *subject = line.rstrip("\n").split(" ", 3)
            subject = subject[0] if subject else ""
            pr, kind = PULL_REQUEST.search(subject), COMMIT_TYPE.match(subject)
            current = (int(ts), int(pr.group(1)) if pr else None, sha[:10], kind.group(1).lower() if kind else "")
            added, removed = [], collections.defaultdict(set)
            count += 1
            if count % 5000 == 0:
                logger.info("%d commits, %d declarations, %d moved", count, len(first), moved)
        elif line.startswith("rename from "):
            renamed_from = line[12:].strip()
        elif line.startswith("rename to "):
            if renamed_from:
                to = line[10:].strip()
                for p, s in [k for k in list(first) if k[0] == renamed_from]:
                    first.setdefault((to, s), first[(p, s)])
            renamed_from = None
        elif line.startswith("diff --git "):
            header = True
        elif header and line.startswith("--- "):
            old_path = line[6:].strip() if line.startswith("--- a/") else None
        elif header and line.startswith("+++ "):
            path = line[6:].strip() if line.startswith("+++ b/") else None
            header = False
        elif path and line.startswith("+"):
            m = ADDED.match(line)
            if m:
                added.append((path, m.group(2).split(".")[-1]))
        elif old_path and line.startswith("-"):
            m = REMOVED.match(line)
            if m:
                removed[m.group(2).split(".")[-1]].add(old_path)
    if current:
        flush()
    logger.info("history: %d commits, %d declarations, %d moved", count, len(first), moved)
    return first


def _log(repo: Path, arguments: list[str], paths: tuple[str, ...] = ()) -> pd.DataFrame:
    """Commits of ``git log <arguments>``: hash, time, authors (the author and the co-authors) and subject."""
    git = ["git", "-c", "safe.directory=*", "-C", str(repo)]
    out = subprocess.run(
        [*git, "log", *arguments, "--no-color", "--format=@@@COMMIT%n%H%n%ct%n%an <%ae>%n%B%n@@@BODYEND", "--", *paths],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    ).stdout
    rows = []
    for block in out.split("@@@COMMIT\n")[1:]:
        head = block.partition("\n@@@BODYEND")[0]
        sha, ts, author, *message = head.split("\n")
        text = "\n".join(message)
        co = [f"{n} <{e}>" for n, e in CO_AUTHOR.findall(text)]
        rows.append(
            {
                "sha": sha,
                "time": int(ts),
                "authors": json.dumps([author, *co]),
                "subject": message[0].strip() if message else "",
            }
        )
    return pd.DataFrame(rows)


def commits(repo: Path, rev: str) -> pd.DataFrame:
    """Every first-parent commit: hash, time, authors (the author and the co-authors) and subject."""
    return _log(repo, [rev, "--first-parent"])


def numbering_order(repo: Path, rev: str, measured: str) -> pd.DataFrame:
    """The commits in the order in which authors are given their numbers: first the first-parent commits since 2024-01-01 that
    touch Mathlib, Archive or Counterexamples, oldest first, then every commit of the measured Mathlib up to 2024-01-01,
    newest first; a commit that is in both is listed once."""
    since = _log(repo, [rev, "--first-parent", "--since=2024-01-01", "--reverse"], ("Mathlib", "Archive", "Counterexamples"))
    before = _log(repo, ["--before=2024-01-02", measured])
    return pd.concat([since, before], ignore_index=True).drop_duplicates("sha", ignore_index=True)
