"""Correlations among the three coordinates over the theorems of Mathlib.

Paper: Supplementary Appendix A.3 and Fig. S1(d)-(f): Pearson correlations of the pairs (C, T), (C, D), (T, D) over all
Mathlib theorems, and within bins of field and entry period (each coordinate minus its bin mean).
"""

from __future__ import annotations

import pandas as pd

PAIRS = (("C", "T"), ("C", "D"), ("T", "D"))


def run(mathlib: pd.DataFrame) -> dict:
    """``mathlib``: the Mathlib theorems with their coordinates and bins (``layer``)."""
    within = mathlib[["C", "T", "D"]] - mathlib.groupby("layer")[["C", "T", "D"]].transform("mean")
    pairs = lambda x: {f"{a}{b}": float(x[a].corr(x[b])) for a, b in PAIRS}  # noqa: E731
    return {"all": pairs(mathlib), "within_bins": pairs(within)}
