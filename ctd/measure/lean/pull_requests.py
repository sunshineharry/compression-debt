"""Mathlib pull requests, and the Mathlib declarations with their introducing commits.

Paper: Methods, "Samples of AI and human main theorems" (AI-assisted theorems carry the label LLM-generated on their
pull request), "Callers" and Supplementary Appendix I (review capacity).
"""

from __future__ import annotations

import json
import logging
import re

import pandas as pd

from ctd import tables
from ctd.measure.lean import history
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

BOTS = {
    "mathlib-bors",
    "leanprover-community-mathlib4-bot",
    "github-actions",
    "dependabot",
    "mathlib-nightly-testing",
    "mathlib-update-dependencies",
}


def pull_requests(work: Workdir) -> pd.DataFrame:
    """One row per pull request as it stood at the retrieval, read from the frozen record (mathlib_pull_requests.tsv).

    A pull request that bors merged is closed with the title "[Merged by Bors] ..." and merged at its closing time.
    """
    r = pd.read_csv(work.sources / "mathlib_pull_requests.tsv", sep="\t", dtype=str, keep_default_na=False)
    time = lambda s: pd.to_datetime(s.replace("", None), utc=True)  # noqa: E731
    closed = time(r.closed)
    return pd.DataFrame(
        {
            "number": r.number.astype("int64"),
            "created": time(r.created),
            "merged": time(r.merged).fillna(closed.where(r.bors_merged == "true")),
            "closed": closed,
            "ai_label": r.ai_label == "true",
            "bot": r.author.isin(BOTS) | r.author.str.endswith("[bot]"),
        }
    )


def entries(work: Workdir, declarations: pd.DataFrame, prs: pd.DataFrame) -> pd.DataFrame:
    """``mathlib_entries`` for the given Mathlib declarations."""
    repo = work.downloads / "lean" / "mathlib" / "mathlib4"
    rev = measured = work.recorded()["mathlib"]["commit"]  # the history is read from the measured commit itself
    first = history.introductions(repo, rev)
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
    return out


def write(work: Workdir) -> None:
    prs = pull_requests(work)
    tables.write(tables.MATHLIB_PRS, prs, work.tables)
    declarations = tables.read(tables.DECLARATIONS, work.tables, filters=[("library", "==", "mathlib")])
    e = entries(work, declarations, prs)
    tables.write(tables.MATHLIB_ENTRIES, e, work.tables)
    logger.info("%d pull requests, %d entries", len(prs), len(e))
