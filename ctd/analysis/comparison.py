"""The two samples that the paper compares: OpenAI's main results and the main results of human projects.

Paper: Methods, "Data" (samples, main results, weights) and "Coordinates and compression debt".
Rows carry the four lengths, |P|w of the development, the field group and a weight: every OpenAI result has weight
one and the main results of a human project share a total weight of one, so that every project counts once.
The samples are nested: ``primary`` is contained in ``extended``, which is contained in ``full``.
"""

from __future__ import annotations

import pandas as pd

from ctd import tables
from ctd.analysis import development
from ctd.analysis.coordinates import coordinates
from ctd.workdir import Workdir

SAMPLES = ("primary", "extended", "full")
HUMAN_COLUMNS = [
    "unit",
    "name",
    "field",
    "toolchain",
    "weight",
    "S_w",
    "P_w_own",
    "S_u",
    "P_u",
    "P_marg",
    "P_w",
    "P_w_all",
]


def census_projects(work: Workdir, sample: str) -> pd.DataFrame:
    """Census projects of the sample with their Lean toolchain, indexed by repository."""
    census = pd.read_csv(work.records / "census.tsv", sep="\t", dtype=str, keep_default_na=False)
    census = census[census["sample"].map(lambda s: bool(s) and SAMPLES.index(s) <= SAMPLES.index(sample))]
    return census.set_index("repo")[["lean_toolchain", "sample"]]


def openai_main_results(work: Workdir) -> pd.DataFrame:
    """The main results of the OpenAI release that depend only on Mathlib, each with weight one."""
    r = tables.read(tables.RESULTS, work.tables, filters=[("main", "==", True), ("library", "==", "openai")])
    r = r.assign(P_w=r.name.map(development.of_library(work, "openai", r.name)))
    out = pd.DataFrame(
        {
            "unit": r.name,
            "name": r.name,
            "field": r.field,
            "toolchain": "",
            "weight": 1.0,
            "S_w": r.S_w,
            "P_w_own": r.P_w_own,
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
    positive |P|w. ``P_w_all`` is the written length of the whole project: the sum of |S|w + |P|w over all its results.
    """
    goals = pd.read_csv(work.records / "annotations" / "main_results" / "result.tsv", sep="\t", dtype=str, keep_default_na=False)
    goals = goals[goals["class"] == "theorem"].assign(weight=lambda g: g.weight.astype(float))
    projects = census_projects(work, sample)
    goals = goals[goals.repo.isin(projects.index)][["repo", "declaration", "weight"]]
    res = tables.read(
        tables.RESULTS,
        work.tables,
        columns=["library", "name", "field", "S_w", "P_w_own", "S_u", "P_u", "P_marg", "sorry"],
    )
    res = res[res.library.isin(projects.index)]
    whole = (res.S_w + res.P_w_own).groupby(res.library).sum()
    m = goals.merge(res, left_on=["repo", "declaration"], right_on=["library", "name"], how="inner")
    m = m[~m.sorry.fillna(False).astype(bool)]
    pw = {}
    for repo, g in m.groupby("repo"):
        for name, value in development.of_library(work, repo, g.name).items():
            pw[(repo, name)] = value
    m = m.assign(P_w=[pw.get((r, n)) for r, n in zip(m.repo, m.name, strict=True)])
    m = m[m.P_w.notna() & (m.P_w > 0)].sort_values("repo", kind="stable")
    return pd.DataFrame(
        {
            "unit": m.repo,
            "name": m.name,
            "field": m.field,
            "toolchain": m.repo.map(projects.lean_toolchain),
            "weight": m.weight,
            "S_w": m.S_w,
            "P_w_own": m.P_w_own,
            "S_u": m.S_u,
            "P_u": m.P_u,
            "P_marg": m.P_marg,
            "P_w": m.P_w.astype(float),
            "P_w_all": m.repo.map(whole).astype(float),
        }
    )[HUMAN_COLUMNS].reset_index(drop=True)


def with_coordinates(openai: pd.DataFrame, human: pd.DataFrame, written: str = "P_w", marginal: bool = False) -> pd.DataFrame:
    """Stack the two samples and add C, T, D, delta, L, tau, delta0.

    ``written`` names the column used as |P|w of the development (``P_w``, or ``P_w_all`` for the whole project);
    ``marginal`` replaces |P|_u by the marginal unfolded length in T.
    """
    t = pd.concat([openai.assign(sample="A"), human.assign(sample="B")], ignore_index=True)
    t["W"] = t[written].astype(float)
    t = t[t.W.notna() & (t.W > 0)].copy()
    c = coordinates(t.S_w, t.S_u, t.P_marg if marginal else t.P_u, t.W, P_w_own=t.P_w_own)
    t["delta0"] = coordinates(t.S_w, t.S_u, t.P_u, t.W, P_w_own=t.P_w_own).delta0  # delta0 always uses |P|_u
    return pd.concat([t, c.drop(columns="delta0")], axis=1)


def openai_unit_modules(work: Workdir, units: list[str]) -> dict[str, list[str]]:
    """Modules of the import closure of each OpenAI main result that hold results, in order of first appearance."""
    results = tables.read(
        tables.RESULTS, work.tables, columns=["library", "name", "module"], filters=[("library", "==", "openai")]
    )
    imports = tables.read(tables.MODULE_IMPORTS, work.tables, filters=[("library", "==", "openai")])
    imported = imports.groupby("module").imported.apply(list).to_dict()
    first_seen = {m: i for i, m in enumerate(results.module.drop_duplicates())}
    module_of = dict(zip(results.name, results.module, strict=True))
    out = {}
    for unit in units:
        seen, stack = {module_of[unit]}, [module_of[unit]]
        while stack:
            for i in imported.get(stack.pop(), []):
                if i.startswith("OAI.") and i not in seen:
                    seen.add(i)
                    stack.append(i)
        out[unit] = sorted((m for m in seen if m in first_seen), key=first_seen.get)
    return out
