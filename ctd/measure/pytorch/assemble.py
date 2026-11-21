"""Measure the main model of every computer-vision paper and write the ``cv_models`` table.

Paper: Supplementary Information, computer vision, "Main model of a paper's code" and Supplementary Fig. S8.

For each paper whose code was downloaded, the declarations of its repository are read and each declaration is
classified as an existing result or as written by the development. It is an existing result when it
  - has the same Type-2 fingerprint as a declaration of a public library of the paper's year,
  - first appeared in the code of an earlier conference, or
  - also appears in the code of another owner at the same conference (a common source).
Then the lengths of every module the development wrote are computed and the main model is chosen. Papers whose code
imports no torch, or whose link to the repository is weak (score below 6 and title overlap with the README below 0.8),
are left out.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from ctd import tables
from ctd.measure.pytorch.declarations import Declaration, scan_tree
from ctd.measure.pytorch.lengths import main_module, module_lengths
from ctd.measure.pytorch.libraries import Libraries
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

MIN_CLASS_TOKENS = 20  # shorter classes are too generic to count as the same code
MAX_DECLARATIONS = 12000  # repositories above this are bundled datasets of code, not a development
MIN_LINK_SCORE = 6  # link score at or above which the repository is taken as the paper's own code
MIN_README_OVERLAP = 0.8  # or the share of title words that the README repeats


@dataclass(frozen=True, slots=True)
class Paper:
    conference: str  # "CVPR 2021"
    start: date
    title: str
    repository: str  # owner/repo
    score: float
    overlap: float
    commit: str
    directory: Path

    @property
    def year(self) -> int:
        return int(self.conference.split()[1])


def read_papers(downloads: Path) -> list[Paper]:
    """Papers whose code was downloaded, from the list that ``ctd.fetch`` wrote (last row of a paper wins)."""
    folder = downloads / "pytorch"
    last: dict[str, dict] = {}
    with open(folder / "papers.jsonl", encoding="utf8") as handle:
        for line in handle:
            row = json.loads(line)
            last[row["page"]] = row
    papers = []
    for row in last.values():
        if row["state"] != "ok":
            continue
        owner, name = row["repository"].split("/")
        directory = folder / "repos" / row["conference"].replace(" ", "") / owner / name
        papers.append(
            Paper(
                row["conference"],
                date.fromisoformat(row["start"]),
                row["title"],
                row["repository"],
                float(row["score"]),
                float(row["overlap"]),
                row["commit"],
                directory,
            )
        )
    return sorted(papers, key=lambda p: (p.start, p.repository))


# Shared with the worker processes by fork: the whole-sample tables are large and read-only.
_conference_rank: dict[str, int] = {}
_first_rank: dict[str, int] = {}  # class fingerprint -> rank of the earliest conference whose code has it
_owner_at: dict[tuple[str, int], str | None] = {}  # (fingerprint, rank) -> the one owner, None if several
_libraries: Libraries | None = None
_library_fingerprints: dict[int, set[str]] = {}


def _class_fingerprints(paper: Paper) -> list[str]:
    scan = scan_tree(str(paper.directory))
    return [d.fingerprint for d in scan.declarations if d.is_class and d.total >= MIN_CLASS_TOKENS]


def _register_sample(papers: list[Paper], pool_size: int) -> None:
    """First pass over all repositories: where does each class fingerprint first appear, and under which owners."""
    context = multiprocessing.get_context("fork")
    with context.Pool(pool_size) as pool:
        for paper, fingerprints in zip(papers, pool.imap(_class_fingerprints, papers, chunksize=4), strict=True):
            rank = _conference_rank[paper.conference]
            owner = paper.repository.split("/")[0].lower()
            for fp in fingerprints:
                if fp not in _first_rank or rank < _first_rank[fp]:
                    _first_rank[fp] = rank
                key = (fp, rank)
                if key not in _owner_at:
                    _owner_at[key] = owner
                elif _owner_at[key] != owner:
                    _owner_at[key] = None


def _existing_results(paper: Paper, declarations: list[Declaration]) -> set[int]:
    rank = _conference_rank[paper.conference]
    owner = paper.repository.split("/")[0].lower()
    in_library = _library_fingerprints[paper.year]

    def shared(fp: str) -> bool:
        if _first_rank.get(fp, rank) < rank:
            return True
        at = (fp, rank)
        return at in _owner_at and (_owner_at[at] is None or _owner_at[at] != owner)

    return {i for i, d in enumerate(declarations) if d.fingerprint in in_library or shared(d.fingerprint)}


def _measure_paper(paper: Paper) -> dict | None:
    """One row of ``cv_models``, or None if the paper has no main model to measure."""
    assert _libraries is not None
    scan = scan_tree(str(paper.directory))
    declarations = scan.declarations
    if len(declarations) > MAX_DECLARATIONS or scan.torch_files == 0:
        return None
    if paper.score < MIN_LINK_SCORE and paper.overlap < MIN_README_OVERLAP:
        return None
    try:
        rows = module_lengths(declarations, _libraries.for_year(paper.year), _existing_results(paper, declarations))
    except RecursionError:
        logger.warning("%s: dependency chain too deep, paper skipped", paper.repository)
        return None
    main = main_module(rows, paper.repository, paper.title)
    if main is None:
        return None
    name, year = paper.conference.split()
    return {
        "conference": name,
        "year": int(year),
        "repository": paper.repository,
        "commit": paper.commit,
        "model": main.name,
        "S_w": main.statement_written,
        "S_u": main.statement_unfolded,
        "P_w": main.proof_written,
        "P_u": main.proof_unfolded,
    }


def _iter_rows(papers: list[Paper], pool_size: int) -> Iterator[dict | None]:
    context = multiprocessing.get_context("fork")
    with context.Pool(pool_size) as pool:
        yield from pool.imap(_measure_paper, papers, chunksize=4)


def measure(work: Workdir) -> None:
    """Write the table cv_models from the repositories and libraries under downloads/pytorch."""
    global _libraries
    papers = read_papers(work.downloads)
    if not papers:
        raise ValueError(f"{work.downloads / 'pytorch' / 'papers.jsonl'}: no paper with downloaded code")
    starts = {p.conference: p.start for p in papers}
    _conference_rank.update({c: r for r, c in enumerate(sorted(starts, key=starts.__getitem__))})
    pool_size = os.cpu_count() or 1
    logger.info("%d papers with code in %d conferences", len(papers), len(starts))

    _libraries = Libraries(work.downloads / "pytorch" / "libraries", {p.year for p in papers})
    for year in {p.year for p in papers}:
        _library_fingerprints[year] = {d.fingerprint for ds in _libraries.for_year(year).values() for d in ds}
    _register_sample(papers, pool_size)
    logger.info("%d class fingerprints in the sample", len(_first_rank))

    rows = [r for r in _iter_rows(papers, pool_size) if r is not None]
    frame = pd.DataFrame(rows)
    target = tables.write(tables.CV_MODELS, frame, work.tables)
    logger.info("cv_models: %d main models written to %s", len(frame), target.name)
