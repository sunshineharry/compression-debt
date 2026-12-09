"""Everything the analysis reads, loaded once from ``ctd.records`` and ``ctd.tables``.

Paper: Methods, "Samples", "Written and unfolded lengths", "Calls by each group of authors". Every development graph keeps
only the names its author wrote; an OpenAI main theorem reaches only declarations in its own import closure. A missing main
theorem is an error. Entry dates are UTC days. Calls: a Mathlib declaration writing a theorem's exact name, of a commit
whose authors are known, disjoint from the theorem's and not AI-assisted; a file of the release or of a primary project
(a project only theorems entered by its version date).
"""

import gc
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ctd import fields, records, tables
from ctd.analysis import metrics
from ctd.workdir import Workdir

PORTING_PERIOD = ("2022-10-01", "2023-07-31")  # Lean 3 to Lean 4 port: one bin of entry
VERSION_QUANTILE = 0.25  # the analysis of calls covers the theorems entered by this quantile of the version dates
SAMPLE_COLUMNS = [
    "unit", "paper", "name", "field", "toolchain", "weight",
    "S_w", "S_w_def", "P_b", "S_u", "P_u", "P_marg", "P_w", "P_w_def", "P_w_all", "n_statement_defs",
]


@dataclass(frozen=True)
class Callers:
    other: pd.DataFrame  # caller, callee, module: declarations of other Mathlib authors
    openai: pd.DataFrame  # module, callee: files of OpenAI's release
    projects: pd.DataFrame  # repo, module, name: files of the primary projects
    n_other: NDArray[np.int64]  # per theorem: calling Mathlib modules of other authors
    n_openai: NDArray[np.int64]  # calling OpenAI files
    n_project: NDArray[np.int64]  # calling (project, file) pairs


@dataclass(frozen=True)
class AnalysisData:
    theorems: pd.DataFrame  # Mathlib theorems: lengths, coordinates, entry, layer, in_scope, y_*, role, blame
    openai: pd.DataFrame  # AI main theorems: SAMPLE_COLUMNS, module, n_reached
    human: dict[str, pd.DataFrame]  # sample -> human main theorems: SAMPLE_COLUMNS
    callers: Callers
    projects: list[str]  # the primary sample's projects, sorted
    versions: dict[str, str]  # primary project -> version date
    cutoff: str  # last entry day of the analysis of calls
    openai_graph: metrics.Graph
    openai_modules: dict[str, str]  # declaration of the release -> module
    openai_closure: dict[str, frozenset[str]]  # AI main theorem -> OAI modules of its import closure
    openai_unit_modules: dict[str, list[str]]  # AI main theorem -> modules of its closure that call Mathlib theorems
    module_theorems: dict[str, NDArray[np.intp]]  # OpenAI module -> rows of ``theorems`` it calls
    kernel_names: pd.Index  # Mathlib's dependency graph (all constants of statements and proofs): nodes
    kernel_edges: NDArray[np.int64]  # and (caller, callee) rows of kernel_names
    results: pd.DataFrame  # library, name, module, kind, S_w, P_w_own, sorry, kernel_fallback, n_helpers, P_b
    entries: pd.DataFrame  # mathlib_entries with ``declared`` and ``counted``
    prs: pd.DataFrame
    mathlib_revisions: pd.DataFrame
    openai_revisions: pd.DataFrame
    census: pd.DataFrame
    first_round: pd.DataFrame


def in_closure(modules: dict[str, str], closure: frozenset[str]) -> Callable[[str], bool]:
    """Whether a declaration of the release (``modules``: its module) lies in an import ``closure``."""
    return lambda d: modules.get(d) in closure


def with_coordinates(frame: pd.DataFrame, written: str = "P_w", marginal: bool = False, statement: str = "S_w") -> pd.DataFrame:
    """Add W (``P_w``, ``P_w_def`` or ``P_w_all``) and the coordinates, T from P_marg if ``marginal``."""
    t = frame.assign(W=frame[written].astype(float))
    return pd.concat([t, metrics.coordinates(t[statement], t["S_u"], t["P_marg"] if marginal else t["P_u"], t["W"])], axis=1)


def stack(
    openai: pd.DataFrame, human: pd.DataFrame, written: str = "P_w", marginal: bool = False, statement: str = "S_w"
) -> pd.DataFrame:
    """Both samples with coordinates, ``sample`` A (AI authors) and B (human authors)."""
    parts = [with_coordinates(f.assign(sample=s), written, marginal, statement) for s, f in (("A", openai), ("B", human))]
    return pd.concat(parts, ignore_index=True)


def _graph_for(library: str, d: pd.DataFrame, own_edges: pd.DataFrame, keyed_by: dict[str, str]) -> metrics.Graph:
    d = d.set_index("name")
    is_def = np.isin(d["kind"].to_numpy(dtype=object), tables.DEFINITION_KINDS)
    return metrics.build_graph(d, own_edges, metrics.development_keys(library, pd.Index(d.index), keyed_by), is_def)


def _mathlib(results: pd.DataFrame, entries: pd.DataFrame, graphs: dict[str, Any]) -> pd.DataFrame:
    is_ml_thm = (results["library"] == "mathlib") & (results["kind"] == tables.THEOREM_KIND) & ~results["kernel_fallback"]
    m = tables.rows(results, is_ml_thm)
    m = tables.rows(m, tables.not_sorry(m)).merge(entries[["name", "commit", "time"]], on="name")
    m["P_w"] = metrics.development_lengths(graphs["mathlib"], m["name"])["P_w"].to_numpy()
    m["P_w_blame"] = metrics.development_lengths(graphs["blame"], m["name"])["P_w"].to_numpy()
    m = tables.rows(m, m["P_w"] > 0).reset_index(drop=True)
    directory = m["module"].str.split(".").str[:3].str.join(".")
    m = m.assign(field=[fields.mathlib_group(mod) for mod in m["module"]], directory=directory)
    m = pd.concat([m, metrics.coordinates(m["S_w"], m["S_u"], m["P_u"], m["P_w"])], axis=1)
    time = m["time"].dt.tz_convert("UTC")
    day = time.dt.strftime("%Y-%m-%d")
    quarter = time.dt.year.astype(str) + "Q" + time.dt.quarter.astype(str)
    period = np.where(day < PORTING_PERIOD[0], "early", np.where(day <= PORTING_PERIOD[1], "porting", quarter))
    lengths = {"lnsw": metrics.log_length(m["S_w"]), "lnpu": metrics.log_length(m["P_u"]), "lnpb": metrics.log_length(m["P_b"])}
    return m.assign(**lengths, entry_day=day, period=period, layer=m["field"] + "|" + period, ts=time.astype("int64") // 1000)

def _callers(
    ml_exact: pd.DataFrame, oai_mod: pd.DataFrame, prj_mod: pd.DataFrame, theorems: pd.DataFrame, entries: pd.DataFrame,
    versions: dict[str, str],
) -> Callers:
    names = theorems["name"]
    authors = dict(zip(entries["name"], entries["author_ids"].map(frozenset), strict=True))
    ai = dict(zip(entries["name"], entries["ai_assisted"], strict=True))
    o = tables.rows(ml_exact, ml_exact["callee"].isin(names) & (ml_exact["caller"] != ml_exact["callee"]))
    o = tables.rows(o, o["caller"].isin(entries["name"]))
    pairs = zip(o["caller"].map(authors.get), o["callee"].map(authors.get), strict=True)
    disjoint = np.array([bool(x) and bool(y) and not x & y for x, y in pairs], dtype=bool)
    other = tables.rows(o, disjoint & ~o["caller"].map(ai.get).astype(bool).to_numpy()).reset_index(drop=True)
    openai = tables.rows(oai_mod, oai_mod["callee"].isin(names)).reset_index(drop=True)
    p = tables.rows(prj_mod, prj_mod["library"].isin(list(versions)) & prj_mod["callee"].isin(names))
    entry = dict(zip(names, theorems["entry_day"], strict=True))
    p = tables.rows(p, np.array([entry[n] <= versions[r] for r, n in zip(p["library"], p["callee"], strict=True)], dtype=bool))
    count = lambda per_callee: names.map(per_callee).fillna(0).to_numpy(dtype=np.int64)  # noqa: E731
    p = p.set_axis(["repo", "module", "name"], axis=1).reset_index(drop=True)
    n_other, n_openai = count(other.groupby("callee")["module"].nunique()), count(openai.groupby("callee").size())
    return Callers(other, openai, p, n_other, n_openai, count(p.groupby("name").size()))


def _human(
    measured: pd.DataFrame, mains: pd.DataFrame, results: pd.DataFrame, projects: pd.DataFrame, graphs: dict[str, Any]
) -> pd.DataFrame:
    missing = sorted(set(measured["repo"]) - set(projects["library"]))
    if missing:
        raise ValueError(f"measured projects missing from the projects table: {missing}")
    m = tables.rows(mains, mains["repo"].isin(measured["repo"]))
    m = m.merge(results, left_on=["repo", "declaration"], right_on=["library", "name"], how="left")
    m = m.sort_values("repo", kind="stable", ignore_index=True)  # groupby visits the repositories in this order
    m["P_w"] = np.concatenate([metrics.development_lengths(graphs[str(r)], g["name"])["P_w"] for r, g in m.groupby("repo")])
    stmt_defs = pd.concat([metrics.statement_definition_lengths(graphs[str(r)], g["name"]) for r, g in m.groupby("repo")])
    m[["S_w_def", "P_w_def", "n_statement_defs"]] = stmt_defs.to_numpy()
    lost = tables.rows(m, ~(m["P_w"] > 0) | ~tables.not_sorry(m.fillna({"sorry": True})))
    if len(lost):
        raise ValueError(f"main theorems missing, using sorry or without |P|w > 0: {lost[['repo', 'declaration']].values}")
    own = tables.rows(results, results["library"].isin(measured["repo"]) & ~results["kernel_fallback"])
    whole = (own["S_w"] + own["P_w_own"]).groupby(own["library"]).sum()
    toolchain = dict(zip(projects["library"], projects["toolchain"], strict=True))
    fmap = dict(zip(measured["repo"], measured["field"], strict=True))
    m = m.assign(unit=m["repo"], paper=m["repo"], field=m["repo"].map(fmap.get), toolchain=m["repo"].map(toolchain.get))
    types = {"P_w": float, "P_w_def": float, "P_w_all": float, "S_w_def": float, "n_statement_defs": int}
    return m.assign(P_w_all=m["repo"].map(dict(whole).get)).astype(types).filter(items=SAMPLE_COLUMNS)


def _closures(units: pd.DataFrame, imports: pd.DataFrame) -> dict[str, frozenset[str]]:
    imported = imports.groupby("module")["imported"].apply(list).to_dict()
    out = {}
    for unit, module in zip(units["name"], units["module"], strict=True):
        seen, todo = {module}, [module]
        while todo:
            for m in imported.get(todo.pop(), []):
                if m.startswith("OAI.") and m not in seen:
                    seen.add(m)
                    todo.append(m)
        out[unit] = frozenset(seen)
    return out


def load(work: Workdir) -> AnalysisData:
    """Read every table and record once."""
    root = work.tables
    declarations = tables.read(tables.DECLARATIONS, root, columns=["library", "name", "module", "kind", "s_tok", "p_tok"])
    bare = declarations.filter(items=["library", "name", "p_tok"]).rename(columns={"p_tok": "P_b"})  # |P|b of each declaration
    results = tables.read(tables.RESULTS, root).merge(bare, on=["library", "name"], how="left")
    del bare
    entries, blame = tables.read(tables.MATHLIB_ENTRIES, root), tables.read(tables.MATHLIB_BLAME, root)
    headers, projects = tables.read(tables.DECLARATION_HEADERS, root), tables.read(tables.PROJECTS, root)
    measured = records.measured_projects(work)
    decl_by_lib = {str(k): d for k, d in declarations.groupby("library")}
    empty_decl = declarations.head(0)
    o_decl = decl_by_lib.get("openai", empty_decl)
    modules = dict(zip(o_decl["name"], o_decl["module"], strict=True))
    del declarations, o_decl

    w_cols = ["caller", "callee", "part", "module", "exact", "written"]
    w_ml = tables.read(tables.WRITTEN_NAMES, root, columns=w_cols, filters=[("library", "==", "mathlib")])
    kernel = tables.rows(w_ml, w_ml["part"].notna())
    codes, kernel_names = pd.factorize(pd.concat([kernel["caller"], kernel["callee"]], ignore_index=True))
    del kernel
    ml_own = tables.rows(w_ml, w_ml["written"] & w_ml["caller"].notna())
    commits = dict(zip(entries["name"], entries["commit"], strict=True))
    name_commits = {n: c for n, c in zip(blame["name"], blame["name_commit"], strict=True) if isinstance(c, str)}
    ml_decl = decl_by_lib.get("mathlib", empty_decl)
    ml_res = tables.rows(results, results["library"] == "mathlib")
    bad_ml = tables.rows(ml_res, ml_res["kernel_fallback"] | ~tables.not_sorry(ml_res))["name"]
    ml_counted = ml_decl.loc[
        ml_decl["module"].str.startswith("Mathlib.")
        & ~ml_decl["name"].str.startswith("_private.")
        & ~ml_decl["kind"].isin(("ctor", "rec"))
        & ~ml_decl["name"].isin(bad_ml),
        "name",
    ]
    g_ml, g_blame = _graph_for("mathlib", ml_decl, ml_own, commits), _graph_for("mathlib", ml_decl, ml_own, name_commits)
    ml_exact = tables.rows(w_ml, w_ml["exact"] & w_ml["caller"].notna()).filter(items=["caller", "callee", "module"])
    del w_ml, ml_own

    oai_dnf: list[Any] = [[("library", "==", "openai"), (f, "==", True)] for f in ("written", "exact")]
    w_oai = tables.read(tables.WRITTEN_NAMES, root, columns=w_cols, filters=oai_dnf)
    oai_own = tables.rows(w_oai, w_oai["written"] & w_oai["caller"].notna())
    g_oai = _graph_for("openai", decl_by_lib.get("openai", empty_decl), oai_own, {})
    oai_mod = tables.rows(w_oai, w_oai["caller"].isna()).filter(items=["module", "callee"]).drop_duplicates(["module", "callee"])
    del w_oai, oai_own

    proj_libs = measured["repo"].tolist()
    prj_dnf: list[Any] = [[("library", "in", proj_libs), (f, "==", True)] for f in ("written", "exact")]
    empty_w = pd.DataFrame(columns=tables.WRITTEN_NAMES.column_names)
    w_prj = tables.read(tables.WRITTEN_NAMES, root, filters=prj_dnf) if proj_libs else empty_w
    prj_own = tables.rows(w_prj, w_prj["written"] & w_prj["caller"].notna())
    own_by_lib, empty_edges = {str(k): g for k, g in prj_own.groupby("library")}, prj_own.head(0)
    graphs: dict[str, Any] = {"mathlib": g_ml, "blame": g_blame, "openai": g_oai} | {
        r: _graph_for(r, decl_by_lib.get(r, empty_decl), own_by_lib.get(r, empty_edges), {}) for r in proj_libs
    }
    prj_cols = ["library", "module", "callee"]
    prj_mod = tables.rows(w_prj, w_prj["caller"].isna()).filter(items=prj_cols).drop_duplicates(prj_cols)
    del w_prj, prj_own, own_by_lib, decl_by_lib
    gc.collect()

    entries = entries.assign(declared=entries["name"].isin(graphs["mathlib"].names), counted=entries["name"].isin(ml_counted))
    theorems = _mathlib(results, entries, graphs)
    theorems = theorems.merge(headers, on="name", how="left").merge(blame, on="name", how="left")
    lines = zip(theorems["line_commits"], theorems["commit"], strict=True)  # every line last changed by the introducing commit
    theorems["unchanged"] = [isinstance(c, list | np.ndarray) and list(c) == [x] for c, x in lines]

    human = _human(measured, records.main_results(work), results, projects, graphs)
    tier = dict(zip(measured["repo"], measured["tier"], strict=True))
    rank = np.array([records.SAMPLES.index(tier[r]) for r in human["unit"]])
    samples = {s: tables.rows(human, rank <= k).reset_index(drop=True) for k, s in enumerate(records.SAMPLES)}
    primary = sorted(set(samples["primary"]["unit"]))
    versions = {r: v for r, v in zip(projects["library"], projects["version_date"], strict=True) if r in primary}
    cutoff = pd.Timestamp(pd.to_datetime(pd.Series(list(versions.values()))).quantile(VERSION_QUANTILE)).strftime("%Y-%m-%d")
    theorems["in_scope"] = (theorems["entry_day"] <= cutoff) & (theorems["period"] != "porting")
    callers = _callers(ml_exact, oai_mod, prj_mod, theorems, entries, versions)
    del ml_exact, oai_mod, prj_mod
    gc.collect()
    theorems = theorems.assign(y_other=callers.n_other > 0, y_openai=callers.n_openai > 0, y_projects=callers.n_project > 0)

    oai = tables.rows(results, (results["library"] == "openai") & results["main"]).sort_values("name", ignore_index=True)
    closure = _closures(oai, tables.read(tables.MODULE_IMPORTS, root, filters=[("library", "==", "openai")]))
    gates = {u: in_closure(modules, c) for u, c in closure.items()}
    lengths = metrics.development_lengths(graphs["openai"], oai["name"], gates)
    stmt_defs = metrics.statement_definition_lengths(graphs["openai"], oai["name"], gates)
    if oai.empty or not (lengths["P_w"] > 0).all() or not tables.not_sorry(oai).all():
        raise ValueError(f"OpenAI main theorems using sorry or without |P|w > 0: {len(oai)} main theorems")
    paper = oai["module"].str.split(".").str[:3].str.join("/")  # OAI/<area>/<paper>: the folder of one paper
    o_field = [fields.openai_group(mod.split(".")[1]) for mod in oai["module"]]
    p_w, n_reached = lengths["P_w"].to_numpy(), lengths["n_reached"].to_numpy()
    s_def, p_def = stmt_defs["S_w_def"].to_numpy(), stmt_defs["P_w_def"].to_numpy()
    n_defs = stmt_defs["n_statement_defs"].to_numpy(dtype=int)
    openai = oai.assign(
        unit=oai["name"], paper=paper, field=o_field, toolchain="", weight=1.0,
        P_w=p_w, P_w_def=p_def, P_w_all=p_w, S_w_def=s_def, n_statement_defs=n_defs,
    )
    openai = openai.assign(n_reached=n_reached).filter(items=[*SAMPLE_COLUMNS, "module", "n_reached"])
    index = pd.Index(theorems["name"])
    module_theorems = {str(m): np.unique(index.get_indexer(c)) for m, c in callers.openai.groupby("module")["callee"]}
    keep = ["library", "name", "module", "kind", "S_w", "P_w_own", "sorry", "kernel_fallback", "n_helpers", "P_b"]
    revision_columns = ["path", "added_time", "S_w_added", "P_b_added", "S_w_latest", "P_b_latest", "latest_time"]
    unit_modules = {u: sorted(m for m in closure[u] if m in module_theorems) for u in openai["unit"]}
    edges = codes.reshape(2, -1).T.astype(np.int64)  # (caller, callee) of each edge of the kernel graph
    return AnalysisData(
        theorems=theorems, openai=openai, human=samples, callers=callers, projects=primary, versions=versions, cutoff=cutoff,
        openai_graph=graphs["openai"], openai_modules=modules, openai_closure=closure, openai_unit_modules=unit_modules,
        module_theorems=module_theorems, kernel_names=pd.Index(kernel_names), kernel_edges=edges,
        results=results.filter(items=keep), entries=entries,
        prs=tables.read(tables.MATHLIB_PRS, root), mathlib_revisions=tables.read(tables.MATHLIB_REVISIONS, root),
        openai_revisions=tables.read(tables.OPENAI_REVISIONS, root, columns=revision_columns),
        census=records.census(work), first_round=records.first_round_screening(work),
    )
