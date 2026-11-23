"""Written lengths of theorems in other versions of Mathlib and of the OpenAI release, read from the git history.

Paper: Methods, "Revision of proofs"; Results, "Shortening of proofs by revision" (Fig. 5b, c and the release's revisions).

Mathlib: every theorem of the measured Mathlib that has an introducing commit is read at that commit, at the last
first-parent commit of the measured version before 23, 182, 365 and 730 days after entry, and at the measured commit. At
each moment it is looked for first in the file that introduced it (among the Lean files that commit changed, the file of
the measured version first) and then in its file at the measured version.

OpenAI release: every theorem and lemma of the measured commit, identified by file, written name and occurrence, is read
in the first commit of the release's history whose file holds it (the commit that added it) and at the latest commit of
the release at the time of analysis (``latest`` in sources.toml).
"""

from __future__ import annotations

import bisect
import logging
import subprocess
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from ctd import tables
from ctd.measure.lean.source import Source

logger = logging.getLogger(__name__)

WORKERS = 8
DAYS = (23, 182, 365, 730)
DAY = 86400


def git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(repository), *arguments],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    ).stdout


class Blobs:
    """File contents at commits, read through one ``git cat-file --batch`` per process."""

    def __init__(self, repository: Path):
        self.process = subprocess.Popen(
            ["git", "-c", "safe.directory=*", "-C", str(repository), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def read(self, commit: str, path: str) -> str | None:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(f"{commit}:{path}\n".encode())
        self.process.stdin.flush()
        head = self.process.stdout.readline().split()
        if len(head) < 3 or head[1] != b"blob":
            return None
        data = self.process.stdout.read(int(head[2]))
        self.process.stdout.read(1)
        return data.decode("utf-8", "replace")


_state: dict = {}


def _source(commit: str, path: str) -> Source | None:
    """The parsed file at a commit; None when the file is missing or empty."""
    cache = _state["sources"]
    key = (commit, path)
    if key not in cache:
        text = _state["blobs"].read(commit, path)
        cache[key] = Source(text) if text else None
    return cache[key]


def _init(repository: Path, times: dict[str, int] | None = None) -> None:
    _state["blobs"] = Blobs(repository)
    _state["repository"] = repository
    _state["times"] = times or {}


# --- Mathlib ------------------------------------------------------------------------------------------------------------


def _mathlib_commit(job: tuple[str, list[tuple[str, str]], list[tuple[str, str]]]) -> list[tuple]:
    """Rows of the theorems introduced by one commit: (name, moment, commit, path, S_w, P_b)."""
    introducing, theorems, moments = job
    _state["sources"] = {}
    changed = [
        f
        for f in git(_state["repository"], "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", introducing).split()
        if f.endswith(".lean")
    ]
    rows = []
    for name, measured_path in theorems:
        candidates = sorted(changed, key=lambda f: f != measured_path)
        introduced_in = next(
            (f for f in candidates if (s := _source(introducing, f)) is not None and s.find(name) is not None), None
        )
        for moment, commit in moments:
            found = None
            for path in [p for p in (introduced_in, measured_path) if p]:
                s = _source(commit, path)
                lengths = s.find(name) if s is not None else None
                if lengths is not None:
                    found = (path, *lengths)
                    break
            rows.append((name, moment, commit, _state["times"][commit], *(found or (None, None, None))))
    return rows


def mathlib(work, checkout: Path, measured: str) -> None:
    """``mathlib_revisions`` for every theorem of ``results`` (Mathlib) with an introducing commit."""
    results = tables.read(
        tables.RESULTS, work.tables, columns=["library", "name", "module", "kind"], filters=[("library", "==", "mathlib")]
    )
    entries = tables.read(tables.MATHLIB_ENTRIES, work.tables, columns=["name", "commit"])
    theorems = results[results.kind == "thm"].merge(entries, on="name")
    first_parent = git(checkout, "rev-list", "--first-parent", "--format=%ct", measured).splitlines()
    times = [int(line) for line in first_parent if not line.startswith("commit")][::-1]
    hashes = git(checkout, "rev-list", "--first-parent", measured).split()[::-1]
    commit_time = {}
    for line in git(checkout, "log", "--no-walk=unsorted", "--format=%H %ct", *sorted(set(theorems.commit))).splitlines():
        sha, ct = line.split()
        commit_time[sha] = int(ct)
    jobs = []
    for introducing, group in theorems.groupby("commit", sort=True):
        t0 = commit_time[introducing]
        moments = [("entry", introducing)]
        moments += [(str(k), hashes[bisect.bisect_left(times, t0 + k * DAY) - 1]) for k in DAYS]
        moments.append(("measured", measured))
        paths = group.module.str.replace(".", "/", regex=False) + ".lean"
        jobs.append((introducing, list(zip(group.name, paths, strict=True)), moments))
    times_of = {**dict(zip(hashes, times, strict=True)), **commit_time}
    rows = []
    with Pool(WORKERS, initializer=_init, initargs=(checkout, times_of)) as pool:
        for i, r in enumerate(pool.imap(_mathlib_commit, jobs, chunksize=4)):
            rows += r
            if i % 2000 == 0:
                logger.info("Mathlib history: %d of %d introducing commits", i, len(jobs))
    frame = pd.DataFrame(rows, columns=tables.MATHLIB_REVISIONS.column_names).astype({"S_w": "Int64", "P_b": "Int64"})
    frame["time"] = pd.to_datetime(frame.time, unit="s", utc=True)
    tables.write(tables.MATHLIB_REVISIONS, frame, work.tables)
    logger.info("Mathlib history: %d theorems, %d rows", len(theorems), len(frame))


# --- OpenAI release ------------------------------------------------------------------------------------------------------


def _release_file(job: tuple[str, str, list[str], str]) -> list[tuple]:
    path, measured, earlier, latest = job
    _state["sources"] = {}
    now = _source(measured, path)
    if now is None:
        return []
    found = {c: {(w, k): (s, p) for w, k, s, p in v.theorems()} for c in earlier if (v := _source(c, path)) is not None}
    last = _source(latest, path)
    at_latest = {(w, k): (s, p) for w, k, s, p in last.theorems()} if last is not None else {}
    rows = []
    for written, k, _, _ in now.theorems():
        added = next(c for c in earlier if (written, k) in found.get(c, {}))
        times = _state["times"]
        rows.append(
            (path, written, k, added, times[added], *found[added][(written, k)], *at_latest.get((written, k), (None, None)))
            + (times[latest],)
        )
    return rows


def openai(work, repository: Path, measured: str, latest: str) -> None:
    """``openai_revisions`` for every theorem and lemma of the release's Lean files at the measured commit, read in the
    commit that added it (the release's history up to the measured commit) and at the latest commit."""
    earlier = git(repository, "rev-list", "--topo-order", "--reverse", measured).split()  # ends with the measured commit
    files = [f for f in git(repository, "ls-tree", "-r", "--name-only", measured, "lean").split() if f.endswith(".lean")]
    jobs = [(f, measured, earlier, latest) for f in files]
    times = {}
    for line in git(repository, "log", "--no-walk=unsorted", "--format=%H %ct", *earlier, latest).splitlines():
        sha, ct = line.split()
        times[sha] = int(ct)
    rows = []
    with Pool(WORKERS, initializer=_init, initargs=(repository, times)) as pool:
        for i, r in enumerate(pool.imap(_release_file, jobs, chunksize=50)):
            rows += r
            if i % 20000 == 0:
                logger.info("release history: %d of %d files", i, len(jobs))
    frame = pd.DataFrame(rows, columns=tables.OPENAI_REVISIONS.column_names).astype(
        {"S_w_latest": "Int64", "P_b_latest": "Int64"}
    )
    for column in ("added_time", "latest_time"):
        frame[column] = pd.to_datetime(frame[column], unit="s", utc=True)
    tables.write(tables.OPENAI_REVISIONS, frame, work.tables)
    logger.info("release history: %d files, %d theorems", len(files), len(frame))
