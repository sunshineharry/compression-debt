"""Mathlib's git history: the commit that introduced each declaration, its time, pull request and authors.

Paper: Methods, "Callers" (calls by other Mathlib authors, AI-assisted commits) and "Shape and use" (entry date).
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


def introductions(
    repo: Path,
    rev: str,
    moves: dict[tuple[str, str], str] | None = None,
    oracle: dict | None = None,
    chosen: dict | None = None,
) -> dict[tuple[str, str], tuple[int, int | None, str, str]]:
    """(file path, short name) -> (commit time, pull request, 10-character hash, commit type) of the first commit.

    When a commit removes and adds a short name that exists in several files, the declaration inherits the date of one
    of them. ``moves`` records which one the paper's reading chose where it is not the file with the smallest path;
    ``oracle`` (a previous reading) is used only to produce that record, which ``chosen`` collects.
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
    paths_of = collections.defaultdict(set)
    current = path = renamed_from = None
    added: list = []
    removed: set = set()
    count = moved = 0

    def flush() -> None:
        nonlocal moved
        for p, s in added:
            if (p, s) in first:
                continue
            if s in removed:
                source = [q for q in paths_of[s] if (q, s) in first]
                if source:
                    default = min(source)
                    if oracle is not None:
                        pick = next((q for q in sorted(source) if first[(q, s)] == oracle.get((p, s))), default)
                    else:
                        pick = (moves or {}).get((p, s), default)
                    if chosen is not None and pick != default:
                        chosen[(p, s)] = pick
                    first[(p, s)] = first[(pick, s)]
                    paths_of[s].add(p)
                    moved += 1
                    continue
            first[(p, s)] = current
            paths_of[s].add(p)

    assert log.stdout is not None
    for line in log.stdout:
        if line.startswith("@@@COMMIT "):
            if current:
                flush()
            _, sha, ts, *subject = line.rstrip("\n").split(" ", 3)
            subject = subject[0] if subject else ""
            pr, kind = PULL_REQUEST.search(subject), COMMIT_TYPE.match(subject)
            current = (int(ts), int(pr.group(1)) if pr else None, sha[:10], kind.group(1).lower() if kind else "")
            added, removed = [], set()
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
                    paths_of[s].add(to)
            renamed_from = None
        elif line.startswith("+++ "):
            path = line[6:].strip() if line.startswith("+++ b/") else None
        elif line.startswith("--- "):
            continue
        elif path and line.startswith("+"):
            m = ADDED.match(line)
            if m:
                added.append((path, m.group(2).split(".")[-1]))
        elif line.startswith("-"):
            m = REMOVED.match(line)
            if m:
                removed.add(m.group(2).split(".")[-1])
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
        head, _, body = block.partition("\n@@@BODYEND")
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
