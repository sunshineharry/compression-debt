"""Everything the use analysis reads, assembled once from the hand-off tables.

Paper: Methods, "Data", "Callers", "Written and used positions". The Mathlib theorems come with their coordinates and
their callers (``library``, ``callers``); OpenAI's main results come with the modules of their import closure and the
Mathlib theorems each module writes; each primary human project comes with the theorems it writes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ctd import tables
from ctd.analysis import comparison
from ctd.analysis import library as library_
from ctd.analysis.comparison import human_main_results, openai_main_results, with_coordinates
from ctd.analysis.use import callers as callers_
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
    theorems = library_.load(work)
    human = human_main_results(work, "primary")
    projects = sorted(human.unit.unique())
    census = pd.read_csv(work.records / "census.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("repo")
    versions = {r: census.version_date[r] for r in projects}
    p25 = pd.to_datetime(pd.Series(versions)).quantile(0.25).strftime("%Y-%m-%d")
    calls = callers_.load(work, theorems, projects)

    openai = openai_main_results(work)
    unit_modules = comparison.openai_unit_modules(work, sorted(openai.name))

    written = tables.read(tables.WRITTEN_NAMES, work.tables, columns=["library", "caller", "callee", "module", "part"])
    mathlib = written[written.library == "mathlib"]
    all_names = set(
        tables.read(tables.RESULTS, work.tables, columns=["library", "name"], filters=[("library", "==", "mathlib")]).name
    ) | set(mathlib[mathlib.part.notna()].caller)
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


def _by_module(rows: pd.DataFrame, index: dict[str, int]) -> dict[str, np.ndarray]:
    x = rows.callee.map(index)
    ok = x.notna()
    return {m: v.values for m, v in x[ok].astype(int).groupby(rows.module[ok])}
