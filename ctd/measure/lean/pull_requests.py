"""Mathlib pull requests, and the Mathlib declarations with their introducing commits.

Paper: Methods, "Data" (AI-assisted theorems carry the label LLM-generated on their pull request), "Callers" and
Supplementary Section "Review capacity".
"""

from __future__ import annotations

import json
import logging
import re
import tomllib
from pathlib import Path

import pandas as pd

from ctd import tables
from ctd.measure.lean import history
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

AI_LABEL = "LLM-generated"
BOTS = {
    "mathlib-bors",
    "leanprover-community-mathlib4-bot",
    "github-actions",
    "dependabot",
    "mathlib-nightly-testing",
    "mathlib-update-dependencies",
}


def read_records(downloads: Path) -> pd.DataFrame:
    """Pull request records as downloaded (GitHub GraphQL nodes)."""
    nodes = json.loads((downloads / "lean" / "mathlib" / "pull_requests.json").read_text())
    return pd.DataFrame(nodes)


def pull_requests(records: pd.DataFrame) -> pd.DataFrame:
    labels = records.labels.map(lambda x: {n["name"] for n in x["nodes"]})
    author = records.author.map(lambda a: (a or {}).get("login", "ghost"))
    merged = records.title.str.startswith("[Merged by Bors]") | records.mergedAt.notna()

    def first_review(row) -> str | None:
        times = [
            r["submittedAt"]
            for r in row.reviews["nodes"]
            if r["author"] and r["author"]["login"] != row.author_login and r["submittedAt"]
        ]
        return min(times) if times else None

    frame = records.assign(author_login=author)
    reviewed = frame.apply(first_review, axis=1)
    time = lambda s: pd.to_datetime(s, utc=True, errors="coerce")  # noqa: E731
    closed = time(records.closedAt)
    merged_at = time(records.mergedAt).fillna(closed.where(merged))
    return pd.DataFrame(
        {
            "number": records.number,
            "created": time(records.createdAt),
            "merged": merged_at,
            "closed": closed,
            "ai_label": labels.map(lambda s: AI_LABEL in s),
            "bot": author.isin(BOTS) | author.str.endswith("[bot]"),
            "first_review": time(reviewed),
        }
    )


def entries(work: Workdir, declarations: pd.DataFrame, prs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``mathlib_entries`` for the given Mathlib declarations and ``pull_request_results``."""
    repo = work.downloads / "lean" / "mathlib" / "mathlib4"
    with open(work.records / "sources.toml", "rb") as handle:
        sources = tomllib.load(handle)["mathlib"]
    rev, measured = sources["history_commit"], sources["commit"]
    moved = pd.read_csv(work.records / "moved_declarations.tsv", sep="\t", dtype=str, keep_default_na=False)
    first = history.introductions(
        repo, rev, moves=dict(zip(zip(moved.path, moved.name, strict=True), moved.moved_from, strict=True))
    )
    log = history.commits(repo, rev)
    names = {}
    ids: dict[str, int] = {}
    norm = lambda s: sorted({re.sub(r"\s+", " ", a.split("<")[0].strip().lower()) for a in json.loads(s)})  # noqa: E731
    numbered = history.numbering_order(repo, rev, measured)
    for sha, authors in zip(numbered.sha.str[:10], numbered.authors, strict=True):
        names[sha] = [ids.setdefault(a, len(ids)) for a in norm(authors)]
    full = dict(zip(log.sha.str[:10], log.sha, strict=True))
    ai_prs = set(prs.number[prs.ai_label & prs.merged.notna()])
    key = declarations.module.str.replace(".", "/", regex=False) + ".lean|" + declarations.name.str.rsplit(".", n=1).str[-1]
    hit = key.isin({f"{p}|{s}" for p, s in first})
    d = declarations[hit].assign(key=key[hit])
    lookup = {f"{p}|{s}": v for (p, s), v in first.items()}
    rec = d.key.map(lookup)
    out = pd.DataFrame(
        {
            "name": d.name.values,
            "path": d.module.str.replace(".", "/", regex=False).values + ".lean",
            "commit": [full[r[2]] for r in rec],
            "time": pd.to_datetime([r[0] for r in rec], unit="s", utc=True),
            "pr": pd.array([r[1] for r in rec], dtype="Int64"),
            "commit_type": [r[3] for r in rec],
            "author_ids": [names.get(r[2], []) for r in rec],
            "ai_assisted": [r[1] in ai_prs for r in rec],
        }
    )
    # Results per pull request come from the declarations present in Mathlib's monthly snapshots, which a single commit does
    # not show (later-deleted declarations count); the counts are recorded as read there.
    counted = pd.read_csv(work.records / "pull_request_results.tsv", sep="\t")
    return out, counted


def write(work: Workdir) -> None:
    prs = pull_requests(read_records(work.downloads))
    tables.write(tables.MATHLIB_PRS, prs, work.tables)
    declarations = tables.read(tables.DECLARATIONS, work.tables, filters=[("library", "==", "mathlib")])
    e, per_pr = entries(work, declarations, prs)
    tables.write(tables.MATHLIB_ENTRIES, e, work.tables)
    tables.write(tables.PULL_REQUEST_RESULTS, per_pr, work.tables)
    logger.info("%d pull requests, %d entries", len(prs), len(e))
