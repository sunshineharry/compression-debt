"""Who calls each Mathlib theorem: other Mathlib authors, OpenAI's modules, human projects.

Paper: Methods, "Calls by each group of authors". A call is a name written in the source of a caller; for a Mathlib caller it is a
declaration, for OpenAI and for the projects a module. Calls by other Mathlib authors are those whose caller's and
callee's introducing commits have known, disjoint author sets, and whose caller's commit is not AI-assisted. Each
project can call only theorems that had entered Mathlib by its version date.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ctd import tables
from ctd.workdir import Workdir


@dataclass
class Callers:
    """Per-theorem counts of calling modules and the projects' calls."""

    n_other: pd.Series  # Mathlib modules of other authors that call the theorem
    n_openai: pd.Series  # OpenAI modules that call it
    n_project: pd.Series  # (project, module) pairs that call it, counting only theorems entered by the project's version date
    project_calls: pd.DataFrame  # (repo, module, name) of the primary projects, the same calls


def written_names(work: Workdir) -> pd.DataFrame:
    w = tables.read(tables.WRITTEN_NAMES, work.tables, columns=["library", "caller", "callee", "module", "exact", "written"])
    return w[w.written | w.exact]  # a name written exactly counts even where it is not the declaration the name resolves to


def other_author_pairs(work: Workdir, names: pd.Series, written: pd.DataFrame) -> pd.DataFrame:
    """Calls (caller, callee, module) of Mathlib declarations on the given theorems by other authors."""
    e = tables.read(tables.MATHLIB_ENTRIES, work.tables, columns=["name", "commit", "author_ids", "ai_assisted"]).set_index(
        "name"
    )
    authors = e.author_ids.map(frozenset)
    pairs = written[(written.library == "mathlib") & written.exact & written.caller.notna() & written.callee.isin(set(names))]
    pairs = pairs[pairs.caller != pairs.callee]
    pairs = pairs[pairs.caller.isin(e.index)]
    a0, a1 = pairs.caller.map(authors), pairs.callee.map(authors)
    other = np.array([bool(x) and bool(y) and not (x & y) for x, y in zip(a0, a1, strict=True)])
    human = other & ~pairs.caller.map(e.ai_assisted).astype(bool).values
    return pairs[human][["caller", "callee", "module"]]


def load(work: Workdir, theorems: pd.DataFrame, projects: list[str], versions: dict[str, str]) -> Callers:
    """Counts for the theorems of ``samples.mathlib.load``; ``projects`` are the primary human projects and ``versions``
    their version dates: a project calls only the theorems that had entered Mathlib by its version date."""
    written = written_names(work)
    n_other = other_author_pairs(work, theorems.name, written).groupby("callee").module.nunique()
    openai = written[(written.library == "openai") & written.caller.isna()][["module", "callee"]].drop_duplicates()
    openai = openai[openai.callee.isin(set(theorems.name))]
    proj = written[written.library.isin(projects) & written.caller.isna()][["library", "module", "callee"]].drop_duplicates()
    entry = dict(zip(theorems.name, theorems.entry_day, strict=True))
    proj = proj[[n in entry and entry[n] <= versions[r] for r, n in zip(proj.library, proj.callee, strict=True)]]
    names = theorems.name
    return Callers(
        n_other=names.map(n_other).fillna(0).astype(int),
        n_openai=names.map(openai.groupby("callee").size()).fillna(0).astype(int),
        n_project=names.map(proj.groupby("callee").size()).fillna(0).astype(int),
        project_calls=proj.rename(columns={"library": "repo", "callee": "name"}),
    )
