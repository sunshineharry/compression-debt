"""Theorems of human projects that later enter Mathlib: how review changes their proofs.

Paper: Results, "Shortening of proofs by revision" (first paragraph; review lowers the compression debt and shortens the
median changed proof); Methods, "Revision of proofs" (first paragraph); Fig. 5(a).

The projects are those of the primary sample. A theorem of a project at its measured version (proved, without ``sorry``)
is matched to the Mathlib theorem with the same full name that entered Mathlib after the commit date of that version; the
two state the same theorem when their written statement lengths differ by less than a factor of 2. On both sides the
proof length is the bare proof together with the helper lemmas of the same file that only this proof calls
(``results.P_w_own``), measured in the same way in the project and in Mathlib. A proof that becomes shorter by a factor r
lowers the debt by 2 ln(1/r) when |S|w and |P|u are held fixed. Intervals resample projects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctd import statistics, tables
from ctd.analysis.samples.main_theorems import version_dates
from ctd.statistics import median
from ctd.workdir import Workdir

SAME_STATEMENT = 2.0


def _stats(d: pd.DataFrame) -> dict:
    changed = d[d.proof_mathlib != d.proof_project]
    ratio = changed.proof_mathlib / changed.proof_project
    return {
        "theorems": len(d),
        "projects": int(d.unit.nunique()),
        "same": int((d.proof_mathlib == d.proof_project).sum()),
        "shorter": int((d.proof_mathlib < d.proof_project).sum()),
        "longer": int((d.proof_mathlib > d.proof_project).sum()),
        "shorter_share_of_changed": float((ratio < 1).mean()) if len(changed) else np.nan,
        "median_ratio_of_changed": median(ratio) if len(changed) else np.nan,
        "debt_lowered": float(np.mean(2 * np.log(d.proof_project / d.proof_mathlib))),
    }


def matched(work: Workdir, mathlib: pd.DataFrame, projects: list[str]) -> pd.DataFrame:
    """The theorems of the projects found in Mathlib (``mathlib``: the Mathlib theorems with their entry days)."""
    r = tables.read(
        tables.RESULTS, work.tables, columns=["library", "name", "kind", "sorry", "kernel_fallback", "S_w", "P_w_own"]
    )
    r = r[r.library.isin(projects) & (r.kind == "thm") & ~r.sorry.fillna(False).astype(bool) & ~r.kernel_fallback]
    x = r.rename(columns={"library": "unit"}).merge(
        mathlib[["name", "entry_day", "S_w", "P_w_own"]], on="name", suffixes=("_p", "_m")
    )
    x = x[x.entry_day > x.unit.map(version_dates(work, projects))]
    same = np.maximum(x.S_w_p, x.S_w_m) < SAME_STATEMENT * np.minimum(x.S_w_p, x.S_w_m)
    x = x[same & (x.P_w_own_p > 0) & (x.P_w_own_m > 0)]
    x = x.rename(columns={"P_w_own_p": "proof_project", "P_w_own_m": "proof_mathlib"})
    return x.astype({"proof_project": float, "proof_mathlib": float}).sort_values(["unit", "name"], ignore_index=True)


def run(work: Workdir, mathlib: pd.DataFrame, projects: list[str]) -> dict:
    """``projects``: the projects of the primary sample."""
    x = matched(work, mathlib, projects)
    out = _stats(x)
    blocks = [d for _, d in x.groupby("unit")]
    generator = statistics.rng("shortening/projects")
    draws = [
        _stats(pd.concat([blocks[i] for i in statistics.draw_blocks(generator, len(blocks))]))
        for _ in range(statistics.REPLICATES)
    ]
    for key in ("shorter_share_of_changed", "median_ratio_of_changed", "debt_lowered"):
        out[key + "_ci"] = statistics.interval([d[key] for d in draws])
    out["review_factor"] = 1 / out["median_ratio_of_changed"]
    out["points"] = x[["proof_project", "proof_mathlib"]].to_dict("list")  # Fig. 5(a)
    return out
