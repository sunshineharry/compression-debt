"""The two samples that the paper compares: OpenAI's main results and the main results of human projects.

Paper: Methods, "Samples of AI and human main theorems" (samples, main theorems, weights) and "Coordinates of
compression and compression debt". Rows carry the four lengths, |P|w of the development, the field group and a weight:
every OpenAI result has weight one and the main results of a human project share a total weight of one, so that every
project counts once. The samples are nested: ``primary`` is contained in ``extended``, which is contained in ``full``.
"""

from __future__ import annotations

import pandas as pd

from ctd import tables
from ctd.analysis.coordinates import lengths
from ctd.analysis.coordinates.coordinates import coordinates
from ctd.analysis.samples import census
from ctd.workdir import Workdir

HUMAN_COLUMNS = [
    "unit",
    "paper",
    "name",
    "field",
    "toolchain",
    "weight",
    "S_w",
    "P_b",
    "S_u",
    "P_u",
    "P_marg",
    "P_w",
    "P_w_all",
]


def openai_main_results(work: Workdir) -> pd.DataFrame:
    """The main results of the OpenAI release that depend only on Mathlib, each with weight one."""
    r = tables.read(tables.RESULTS, work.tables, filters=[("main", "==", True), ("library", "==", "openai")])
    bare = lengths.bare_proofs(work, ["openai"])
    r = r.assign(P_w=r.name.map(lengths.of_library(work, "openai", r.name)), P_b=[bare[("openai", n)] for n in r.name])
    out = pd.DataFrame(
        {
            "unit": r.name,
            "paper": r.module.str.split(".").str[:3].str.join("/"),  # OAI/<area>/<paper>: the release's folder of one paper
            "name": r.name,
            "field": r.field,
            "toolchain": "",
            "weight": 1.0,
            "S_w": r.S_w,
            "P_b": r.P_b,
            "S_u": r.S_u,
            "P_u": r.P_u,
            "P_marg": r.P_marg,
            "P_w": r.P_w,
            "P_w_all": r.P_w,
        }
    )
    return out.sort_values("name", ignore_index=True)


def human_main_results(work: Workdir, sample: str) -> pd.DataFrame:
    """Proved main results of the sample's human projects, one row per result.

    A result is kept if it is a theorem among its project's stated goals, does not use ``sorry`` and has a
    positive |P|w. ``P_w_all`` is the written length of the whole project: the sum of |S|w + |P|w over all its results that
    have written names.
    """
    goals = pd.read_csv(work.records / "annotations" / "main_results" / "result.tsv", sep="\t", dtype=str, keep_default_na=False)
    goals = goals[goals["class"] == "theorem"]
    projects = census.projects(work, sample)
    pinned = tables.read(tables.PROJECTS, work.tables).set_index("library").toolchain
    goals = goals[goals.repo.isin(projects.index)][["repo", "goal", "declaration"]]
    res = tables.read(
        tables.RESULTS,
        work.tables,
        columns=["library", "name", "field", "S_w", "P_w_own", "S_u", "P_u", "P_marg", "sorry", "kernel_fallback"],
    )
    res = res[res.library.isin(projects.index)]
    written = res[~res.kernel_fallback]  # declarations without a written name are generated, not written by the authors
    whole = (written.S_w + written.P_w_own).groupby(written.library).sum()
    m = goals.merge(res, left_on=["repo", "declaration"], right_on=["library", "name"], how="inner")
    m = m[~m.sorry.fillna(False).astype(bool)]
    pw = {}
    for repo, g in m.groupby("repo"):
        for name, value in lengths.of_library(work, repo, g.name).items():
            pw[(repo, name)] = value
    bare = lengths.bare_proofs(work, set(m.repo))
    m = m.assign(
        P_w=[pw.get((r, n)) for r, n in zip(m.repo, m.name, strict=True)],
        P_b=[bare[(r, n)] for r, n in zip(m.repo, m.name, strict=True)],
    )
    m = m[m.P_w.notna() & (m.P_w > 0)].sort_values("repo", kind="stable")
    # a project has weight one among its main theorems that are kept: shared equally by its goals, and a goal's share
    # equally by its declarations
    m = m.assign(weight=1 / m.groupby("repo").goal.transform("nunique") / m.groupby(["repo", "goal"]).goal.transform("size"))
    return pd.DataFrame(
        {
            "unit": m.repo,
            "paper": m.repo,
            "name": m.name,
            "field": m.field,
            "toolchain": m.repo.map(pinned),
            "weight": m.weight,
            "S_w": m.S_w,
            "P_b": m.P_b,
            "S_u": m.S_u,
            "P_u": m.P_u,
            "P_marg": m.P_marg,
            "P_w": m.P_w.astype(float),
            "P_w_all": m.repo.map(whole).astype(float),
        }
    )[HUMAN_COLUMNS].reset_index(drop=True)


def version_dates(work: Workdir, projects: list[str]) -> dict[str, str]:
    """The commit date of each project's measured version (``projects`` table)."""
    dated = tables.read(tables.PROJECTS, work.tables).set_index("library").version_date
    return {r: dated[r] for r in projects}


def cutoff(versions: dict[str, str]) -> str:
    """The 25th percentile of the projects' version dates: the theorems that entered by then could be called by most of
    the projects."""
    return pd.to_datetime(pd.Series(versions)).quantile(0.25).strftime("%Y-%m-%d")


def with_coordinates(openai: pd.DataFrame, human: pd.DataFrame, written: str = "P_w", marginal: bool = False) -> pd.DataFrame:
    """Stack the two samples and add C, T, D, delta, L, tau.

    ``written`` names the column used as |P|w of the development (``P_w``, or ``P_w_all`` for the whole project);
    ``marginal`` replaces |P|_u by the marginal unfolded length in T.
    """
    t = pd.concat([openai.assign(sample="A"), human.assign(sample="B")], ignore_index=True)
    t["W"] = t[written].astype(float)
    t = t[t.W.notna() & (t.W > 0)].copy()
    return pd.concat([t, coordinates(t.S_w, t.S_u, t.P_marg if marginal else t.P_u, t.W)], axis=1)


def openai_unit_modules(work: Workdir, units: list[str]) -> dict[str, list[str]]:
    """Modules of the import closure of each OpenAI main result that hold results, in the order of their names."""
    results = tables.read(
        tables.RESULTS, work.tables, columns=["library", "name", "module"], filters=[("library", "==", "openai")]
    )
    imports = tables.read(tables.MODULE_IMPORTS, work.tables, filters=[("library", "==", "openai")])
    imported = imports.groupby("module").imported.apply(list).to_dict()
    holding = set(results.module)
    module_of = dict(zip(results.name, results.module, strict=True))
    out = {}
    for unit in units:
        seen, stack = {module_of[unit]}, [module_of[unit]]
        while stack:
            for i in imported.get(stack.pop(), []):
                if i.startswith("OAI.") and i not in seen:
                    seen.add(i)
                    stack.append(i)
        out[unit] = sorted(m for m in seen if m in holding)
    return out
