"""Mathlib's git history: the commit that introduced each declaration (by file path and short name), its pull request, authors.

Paper: Methods, "Calls by each group of authors" (calls by other Mathlib contributors, AI-assisted commits, entry dates)."""

import logging
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from ctd.measure.lean.syntax import DECLARATION

logger = logging.getLogger(__name__)

GIT = ["git", "-c", "safe.directory=*"]
PULL_REQUEST = re.compile(r"\(#(\d+)\)\s*$")
COMMIT_TYPE = re.compile(r"^(?:\[Merged by Bors\] - )?(\w+)")
CO_AUTHOR = re.compile(r"^Co-authored-by:\s*(.+?)\s*<[^>]*>", re.I | re.M)
Introduction = tuple[int, int | None, str, str]  # commit time, pull request, 10-character hash, commit type


def _short_name(diff_line: str) -> str | None:
    """Short name of the declaration a diff line adds or removes (indented, with modifiers, «name» or ``name.{u}`` too)."""
    m = DECLARATION.match(diff_line[1:])
    return m["name"].replace("«", "").replace("»", "").rsplit(".", 1)[-1] if m and m["name"] else None


def introductions(repo: Path, rev: str) -> dict[tuple[str, str], Introduction]:
    """(file path, short name) -> the first first-parent commit that added it. A declaration that a commit adds under a short
    name it removes from another file was moved and keeps its introduction there (the earliest, then smallest path); a
    renamed file keeps the introductions of its declarations."""
    first: dict[tuple[str, str], Introduction] = {}
    by_path: defaultdict[str, set[str]] = defaultdict(set)  # short names with an introduction in each file
    current: Introduction | None = None
    path = old_path = renamed_from = None
    header = False  # inside a file's diff header, whose "--- a/" and "+++ b/" lines name its old and new path
    added: list[tuple[str, str]] = []
    removed: defaultdict[str, set[str]] = defaultdict(set)  # short name -> files this commit removes it from
    count = moved = 0

    def record(p: str, s: str, introduction: Introduction) -> None:
        first.setdefault((p, s), introduction)
        by_path[p].add(s)

    def flush() -> None:
        nonlocal moved
        for p, s in added:
            if current is not None and (p, s) not in first:
                sources = [q for q in removed.get(s, ()) if (q, s) in first]
                moved += bool(sources)
                record(p, s, first[min(sources, key=lambda q: (first[q, s][0], q)), s] if sources else current)

    command = [*GIT, "-C", str(repo), "log", rev, "--reverse", "-p", "-M", "--first-parent", "--diff-merges=first-parent"]
    command += ["--no-color", "--format=@@@COMMIT %H %ct %s", "--", "Mathlib"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, errors="replace", bufsize=1 << 20) as log:
        assert log.stdout is not None
        for line in log.stdout:
            if line.startswith("@@@COMMIT "):
                flush()
                sha, ts, subject = [*line[10:].rstrip("\n").split(" ", 2), ""][:3]
                pr, kind = PULL_REQUEST.search(subject), COMMIT_TYPE.match(subject)
                current = (int(ts), int(pr.group(1)) if pr else None, sha[:10], kind.group(1).lower() if kind else "")
                added, removed, count = [], defaultdict(set), count + 1
            elif line.startswith("rename from "):
                renamed_from = line[12:].strip()
            elif line.startswith("rename to "):
                for s in list(by_path.get(renamed_from or "", ())):
                    record(line[10:].strip(), s, first[renamed_from or "", s])
                renamed_from = None
            elif line.startswith("diff --git "):
                header = True
            elif header and line.startswith("--- "):
                old_path = line[6:].strip() if line.startswith("--- a/") else None
            elif header and line.startswith("+++ "):
                path, header = (line[6:].strip() if line.startswith("+++ b/") else None), False
            elif path and line.startswith("+") and (s := _short_name(line)):
                added.append((path, s))
            elif old_path and line.startswith("-") and (s := _short_name(line)):
                removed[s].add(old_path)
        flush()
    if log.returncode:
        raise subprocess.CalledProcessError(log.returncode, log.args)
    logger.info("history: %d commits, %d declarations, %d moved", count, len(first), moved)
    return first


def authors(repo: Path, rev: str) -> dict[str, list[str]]:
    """Every first-parent commit, oldest first -> the names of its author and co-authors."""
    command = ["log", rev, "--first-parent", "--reverse", "--no-color", "--format=@@@COMMIT%n%H%n%an%n%B%n@@@BODYEND"]
    out = subprocess.run([*GIT, "-C", str(repo), *command], capture_output=True, text=True, errors="replace", check=True).stdout
    commits = {}
    for block in out.split("@@@COMMIT\n")[1:]:
        sha, author, *message = block.partition("\n@@@BODYEND")[0].split("\n")
        commits[sha] = [author, *CO_AUTHOR.findall("\n".join(message))]
    return commits
