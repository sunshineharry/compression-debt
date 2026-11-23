"""Ratio of the written proof length of AI authors to that of human authors with lengths held fixed.

Paper: Methods, "Displacement between AI and human main theorems" (second paragraph); Results ("roughly 7 times" and the
regressions on unfolded lengths); Supplementary Appendix H and Table S5 (with the matching on unfolded proof length).

Regressions: weighted least squares of ln|P|w on an indicator of AI authors, fixed effects for each field group and the
logarithms of the lengths held fixed (|P|u enters as max(|P|u, |P|w), as in T); each sample has the same total weight and
the main theorems of a human project share the weight of the project. The exponential of the indicator's coefficient is
the ratio. Matching: each AI main theorem is compared with the human main theorems whose unfolded proof length differs by
less than a factor e^0.5, as ln|P|w of the AI main theorem minus the project-weighted median of theirs (the medians of
the displacement); the ratio is the exponential of the mean over the AI main theorems that have a match.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctd import statistics
from ctd.analysis.coordinates.coordinates import log_length
from ctd.analysis.written.comparison import displacement

MATCH = 0.5  # largest difference in ln|P|u of a matched pair
HELD_FIXED = {
    "written_statement": ("S_w",),
    "unfolded_statement": ("S_u",),
    "written_and_unfolded_statement": ("S_w", "S_u"),
    "unfolded_statement_and_proof": ("S_u", "P_u_floor"),
    "all_three": ("S_w", "S_u", "P_u_floor"),
}


def _regression(t: pd.DataFrame, columns: tuple[str, ...]) -> float:
    y = log_length(t.W.values)
    X = [(t["sample"] == "A").astype(float).values] + [log_length(t[c].values) for c in columns]
    X = np.column_stack(X + [pd.get_dummies(t.field).astype(float).values])
    w = t.weight.values.copy()
    a = t["sample"].values == "A"
    w[a] = w[a] / w[a].sum()
    w[~a] = w[~a] / w[~a].sum()
    root = np.sqrt(w)
    b = np.linalg.lstsq(X * root[:, None], y * root, rcond=None)[0]
    return float(np.exp(b[0]))


def _matching(t: pd.DataFrame) -> tuple[float, int]:
    a, h = t[t["sample"] == "A"], t[t["sample"] == "B"]
    proof = log_length(h.P_u_floor.values)
    weight, written = h.weight.values, log_length(h.W.values)
    gaps = []
    for ai_proof, ai_written in zip(log_length(a.P_u_floor.values), log_length(a.W.values), strict=True):
        match = np.abs(proof - ai_proof) < MATCH
        if match.any():
            gaps.append(ai_written - statistics.weighted_median(written[match], weight[match]))
    return float(np.exp(np.mean(gaps))), len(gaps)


def _bootstrap(t: pd.DataFrame, statistic, name: str) -> list[float]:
    """The interval of the statistic over replicates that resample human projects and AI main theorems (as in Table S4)."""
    blocks = displacement.blocks_of(t)
    generator = statistics.rng(f"ratio/{name}")
    return statistics.interval([statistic(displacement.resample(blocks, generator)) for _ in range(statistics.REPLICATES)])


def run(main: pd.DataFrame) -> dict:
    """``main``: both samples of main theorems with coordinates (primary sample)."""
    t = main.assign(P_u_floor=np.maximum(main.P_u.astype(float), main.W))
    out = {
        key: {"value": _regression(t, columns), "ci": _bootstrap(t, lambda d, c=columns: _regression(d, c), key)}
        for key, columns in HELD_FIXED.items()
    }
    value, matched = _matching(t)
    out["matching"] = {"value": value, "matched": matched, "ci": _bootstrap(t, lambda d: _matching(d)[0], "matching")}
    return out
