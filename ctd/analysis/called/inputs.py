"""Everything the use analysis reads, assembled once from the hand-off tables.

Paper: Methods, "Calls by each group of authors", "Association between compression debt and being called", "Main
theorems written and theorems called". The Mathlib theorems come with their coordinates and their callers (``library``,
``callers``); OpenAI's main results come with the modules of their import closure and the Mathlib theorems each module
writes; each primary human project comes with the theorems it writes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ctd import tables
from ctd.analysis.called import callers as callers_
from ctd.analysis.coordinates import lengths
from ctd.analysis.samples import main_theorems, mathlib
from ctd.analysis.samples.main_theorems import human_main_results, openai_main_results, with_coordinates
from ctd.workdir import Workdir


@dataclass
class Inputs:
    theorems: pd.DataFrame  # Mathlib theorems with coordinates, entry day, layer
    callers: callers_.Callers
    projects: list[str]  # primary human projects, sorted
    versions: dict[str, str]  # project -> version date
    version_p25: str  # 25th percentile of the version dates
    openai_units: list[str]  # OpenAI main results, sorted
    unit_modules: dict[str, list[str]]  # unit -> modules of its import closure that hold results
    module_theorems: dict[str, np.ndarray]  # OpenAI module -> indices (into theorems) of the theorems it writes
    module_names: dict[str, np.ndarray]  # OpenAI module -> indices into all Mathlib names of the names it writes
    library_names: dict[str, int]  # every Mathlib name -> index
    main: pd.DataFrame  # coordinates of both samples' main results (baseline reading)


def load(work: Workdir) -> Inputs:
    theorems = mathlib.load(work).copy()
    human = human_main_results(work, "primary")
    projects = sorted(human.unit.unique())
    versions = main_theorems.version_dates(work, projects)
    p25 = main_theorems.cutoff(versions)
    calls = callers_.load(work, theorems, projects, versions)
    theorems["y_other"] = calls.n_other.values > 0
    theorems["y_openai"] = calls.n_openai.values > 0
    theorems["y_projects"] = calls.n_project.values > 0
    theorems = _with_sources(work, theorems)

    openai = openai_main_results(work)
    unit_modules = main_theorems.openai_unit_modules(work, sorted(openai.name))

    written = tables.read(tables.WRITTEN_NAMES, work.tables, columns=["library", "caller", "callee", "module", "part"])
    mathlib_written = written[written.library == "mathlib"]
    all_names = set(
        tables.read(tables.RESULTS, work.tables, columns=["library", "name"], filters=[("library", "==", "mathlib")]).name
    ) | set(mathlib_written[mathlib_written.part.notna()].caller)
    library_names = {n: i for i, n in enumerate(sorted(all_names))}
    oai = written[(written.library == "openai") & written.caller.isna()][["module", "callee"]]
    theorem_index = {n: i for i, n in enumerate(theorems.name)}
    module_theorems = _by_module(oai, theorem_index)
    module_names = _by_module(oai, library_names)
    return Inputs(
        theorems,
        calls,
        projects,
        versions,
        p25,
        sorted(openai.name),
        unit_modules,
        module_theorems,
        module_names,
        library_names,
        with_coordinates(openai, human),
    )


def _with_sources(work: Workdir, theorems: pd.DataFrame) -> pd.DataFrame:
    """Add each theorem's role (keyword, simp attribute, names in its statement), the commits that last changed its lines,
    and its |P|w with the supporting declarations of the commit that last changed its name's line."""
    headers = tables.read(tables.DECLARATION_HEADERS, work.tables, filters=[("library", "==", "mathlib")])
    blame = tables.read(tables.MATHLIB_BLAME, work.tables)
    out = theorems.merge(headers.drop(columns="library"), on="name", how="left").merge(blame, on="name", how="left")
    keys = {n: c for n, c in zip(blame.name, blame.name_commit, strict=True) if isinstance(c, str)}
    out["P_w_by_name_line"] = out.name.map(lengths.of_library(work, "mathlib", out.name, keys=keys))
    return out


def _by_module(rows: pd.DataFrame, index: dict[str, int]) -> dict[str, np.ndarray]:
    x = rows.callee.map(index)
    ok = x.notna()
    return {m: v.values for m, v in x[ok].astype(int).groupby(rows.module[ok])}
