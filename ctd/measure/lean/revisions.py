"""Written lengths of theorems in earlier and later versions of Mathlib and of the OpenAI release, read from git history.

Paper: Methods, "Revision of proofs"; Results, "Shortening of proofs by revision" (Fig. 5b, c and the release's revisions)."""

import atexit
import bisect
import logging
import subprocess
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pandas as pd

from ctd import records, tables
from ctd.measure.lean.compile import GIT, MATHLIB, RELEASE, git
from ctd.measure.lean.ilean import WORKERS
from ctd.measure.lean.syntax import Source
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

DAYS, DAY = (23, 182, 365, 730), 86400
_state: dict[str, Any] = {}  # of a worker process: git cat-file, repository, commit times, sources parsed for the job


def _init(repository: Path, times: dict[str, int]) -> None:
    cat = subprocess.Popen([*GIT, "-C", str(repository), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    atexit.register(cat.communicate)  # closes its input, so that it ends
    _state.update(cat=cat, repository=repository, times=times)


def _source(commit: str, path: str) -> Source | None:
    """The parsed file at a commit, read through the worker's ``git cat-file --batch``; None if it is missing or empty."""
    if (commit, path) not in _state["sources"]:
        cat = _state["cat"]
        cat.stdin.write(f"{commit}:{path}\n".encode())
        cat.stdin.flush()
        head = cat.stdout.readline().split()  # <hash> blob <size>, then the content and a line break
        text = cat.stdout.read(int(head[2]) + 1)[:-1].decode("utf-8", "replace") if head[1:2] == [b"blob"] else ""
        _state["sources"][commit, path] = Source(text) if text else None
    return _state["sources"][commit, path]


def _times(repository: Path, *arguments: str) -> dict[str, int]:
    """Commit time of each commit that ``git log arguments`` lists, in its order."""
    return {h: int(t) for h, t in (line.split() for line in git(repository, "log", "--format=%H %ct", *arguments).splitlines())}


def commit_before(hashes: list[str], times: list[int], t: int) -> str | None:
    """The last of ``hashes`` (oldest first, committed at ``times``) committed before ``t``; None if none is."""
    k = bisect.bisect_left(times, t) - 1
    return hashes[k] if k >= 0 else None


def _mathlib_commit(job: tuple[str, list[tuple[str, str]], list[tuple[str, str]]]) -> list[tuple[Any, ...]]:
    """Rows (name, moment, commit, time, path, S_w, P_b) of the theorems one commit introduced, each read in the file that
    introduced it (of the files the commit changed, its measured file first), else in its measured file."""
    introducing, theorems, moments = job
    _state["sources"] = {}
    changed = git(_state["repository"], "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", introducing).split()
    rows = []
    for name, measured_path in theorems:
        candidates = sorted((f for f in changed if f.endswith(".lean")), key=lambda f: f != measured_path)
        introduced_in = next((f for f in candidates if (s := _source(introducing, f)) and s.find(name)), None)
        for moment, commit in moments:
            paths = [p for p in (introduced_in, measured_path) if p]
            found = next(((p, *n) for p in paths if (s := _source(commit, p)) and (n := s.find(name))), (None, None, None))
            rows.append((name, moment, commit, _state["times"][commit], *found))
    return rows


def mathlib(work: Workdir) -> None:
    """``mathlib_revisions``: each Mathlib theorem with an introducing commit, at that commit, at the last first-parent commit
    before 23, 182, 365 and 730 days later (none past the measured commit), and at the measured commit."""
    checkout, measured = work.lean / MATHLIB, records.sources(work)["mathlib"]["commit"]
    results = tables.read(tables.RESULTS, work.tables, ["library", "name", "module", "kind"], [("library", "==", "mathlib")])
    entries = tables.read(tables.MATHLIB_ENTRIES, work.tables, columns=["name", "commit"])
    theorems = tables.rows(results, results["kind"] == tables.THEOREM_KIND).merge(entries, on="name")
    first_parent = _times(checkout, "--first-parent", "--reverse", measured)
    hashes, times = list(first_parent), list(first_parent.values())
    commit_time = first_parent | _times(checkout, "--no-walk=unsorted", *sorted(set(theorems["commit"])))
    jobs = []
    for introducing, group in theorems.groupby("commit", sort=True):
        t0 = commit_time[str(introducing)]
        later = [(str(k), commit_before(hashes, times, t0 + k * DAY)) for k in DAYS if t0 + k * DAY <= commit_time[measured]]
        moments = [("entry", str(introducing)), *((k, c) for k, c in later if c), ("measured", measured)]
        paths = group["module"].str.replace(".", "/", regex=False) + ".lean"
        jobs.append((str(introducing), list(zip(group["name"], paths, strict=True)), moments))
    with Pool(WORKERS, initializer=_init, initargs=(checkout, commit_time)) as pool:
        rows = [row for r in pool.imap(_mathlib_commit, jobs, chunksize=4) for row in r]
    frame = pd.DataFrame(rows, columns=tables.MATHLIB_REVISIONS.column_names).astype({"S_w": "Int64", "P_b": "Int64"})
    tables.write(tables.MATHLIB_REVISIONS, frame.assign(time=pd.to_datetime(frame["time"], unit="s", utc=True)), work.tables)
    logger.info("Mathlib history: %d theorems, %d rows", len(theorems), len(frame))


def _release_file(job: tuple[str, str, list[str], str]) -> list[tuple[Any, ...]]:
    path, measured, earlier, latest = job
    _state["sources"] = {}
    if (now := _source(measured, path)) is None:
        return []
    found = {c: {(w, k): (s, p) for w, k, s, p in v.theorems()} for c in earlier if (v := _source(c, path)) is not None}
    at_latest = {(w, k): (s, p) for w, k, s, p in last.theorems()} if (last := _source(latest, path)) else {}
    rows, times = [], _state["times"]
    for written, k, _, _ in now.theorems():
        added = next(c for c in earlier if (written, k) in found.get(c, {}))
        lengths = (*found[added][written, k], *at_latest.get((written, k), (None, None)))
        rows.append((path, written, k, added, times[added], *lengths, times[latest]))
    return rows


def openai(work: Workdir) -> None:
    """``openai_revisions``: each theorem and lemma of the release at the measured commit (file, written name, occurrence), in
    the first commit whose file holds it and at the latest commit (``latest`` in sources.toml)."""
    repository, recorded = work.lean / RELEASE, records.sources(work)["openai"]
    measured, latest = recorded["commit"], recorded["latest"]
    earlier = git(repository, "rev-list", "--topo-order", "--reverse", measured).split()  # ends with the measured commit
    files = [f for f in git(repository, "ls-tree", "-r", "--name-only", measured, "lean").split() if f.endswith(".lean")]
    times = _times(repository, "--no-walk=unsorted", *earlier, latest)
    with Pool(WORKERS, initializer=_init, initargs=(repository, times)) as pool:
        rows = [row for r in pool.imap(_release_file, [(f, measured, earlier, latest) for f in files], chunksize=50) for row in r]
    lengths = {"S_w_latest": "Int64", "P_b_latest": "Int64"}
    frame = pd.DataFrame(rows, columns=tables.OPENAI_REVISIONS.column_names).astype(lengths)
    times_of = {c: pd.to_datetime(frame[c], unit="s", utc=True) for c in ("added_time", "latest_time")}
    tables.write(tables.OPENAI_REVISIONS, frame.assign(**times_of), work.tables)
    logger.info("release history: %d files, %d theorems", len(files), len(frame))
