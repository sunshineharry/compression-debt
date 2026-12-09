"""Mathlib pull requests, and the Mathlib declarations with their introducing commits.

Paper: Methods, "Samples of AI and human main theorems" (the label LLM-generated), "Callers", Supplementary Appendix I."""

import logging
import re

import pandas as pd

from ctd import records, tables
from ctd.measure.lean import history
from ctd.measure.lean.compile import MATHLIB
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

BOTS = {"mathlib-bors", "leanprover-community-mathlib4-bot", "mathlib-nightly-testing", "mathlib-update-dependencies"}
BOTS |= {"github-actions", "dependabot"}


def pull_requests(work: Workdir) -> pd.DataFrame:
    """Pull requests as retrieved; one that bors merged is closed as "[Merged by Bors] ..." and merged at its closing."""
    r = records.mathlib_pull_requests_raw(work)
    created, merged, closed = (pd.to_datetime(r[c].replace("", None), utc=True) for c in ("created", "merged", "closed"))
    bot = r["author"].isin(list(BOTS)) | r["author"].str.endswith("[bot]")
    merged = merged.fillna(closed.where(r["bors_merged"] == "true"))
    frame = {"number": r["number"].astype("int64"), "created": created, "merged": merged, "closed": closed}
    return pd.DataFrame({**frame, "ai_label": r["ai_label"] == "true", "bot": bot})


def entries(work: Workdir, declarations: pd.DataFrame, prs: pd.DataFrame) -> pd.DataFrame:
    """``mathlib_entries``; authors are numbered by first commit, one author whatever the case, spacing and e-mail."""
    repo, measured = work.lean / MATHLIB, records.sources(work)["mathlib"]["commit"]
    first, authors = history.introductions(repo, measured), history.authors(repo, measured)
    ids: dict[str, int] = {}
    numbered = {}
    for sha, names in authors.items():
        normalized = sorted({re.sub(r"\s+", " ", x.strip().lower()) for x in names})
        numbered[sha[:10]] = [ids.setdefault(a, len(ids)) for a in normalized]
    full = {sha[:10]: sha for sha in authors}
    ai_prs = set(prs["number"][prs["ai_label"] & prs["merged"].notna()])
    rows = []
    for name, module in zip(declarations["name"], declarations["module"], strict=True):
        path = module.replace(".", "/") + ".lean"
        if (r := first.get((path, name.rsplit(".", 1)[-1]))) is not None:
            rows.append((name, path, full[r[2]], r[0], r[1], r[3], numbered.get(r[2], []), r[1] in ai_prs))
    out = pd.DataFrame(rows, columns=tables.MATHLIB_ENTRIES.column_names)
    return out.assign(time=pd.to_datetime(out["time"], unit="s", utc=True), pr=out["pr"].astype("Int64"))


def write(work: Workdir) -> None:
    prs = pull_requests(work)
    tables.write(tables.MATHLIB_PRS, prs, work.tables)
    e = entries(work, tables.read(tables.DECLARATIONS, work.tables, filters=[("library", "==", "mathlib")]), prs)
    tables.write(tables.MATHLIB_ENTRIES, e, work.tables)
    logger.info("%d pull requests, %d entries", len(prs), len(e))
