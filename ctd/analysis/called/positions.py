"""Compression debt of the theorems called by AI and human authors.

Paper: Methods, "Main theorems written and theorems called", Eq. (used), and "Association between compression debt and
being called", Eq. (residual); Results, "Compression debt of the theorems called by AI authors"; Fig. 3.

For an AI main theorem or a human project, u is the median debt of the Mathlib theorems it calls (a project only the
theorems that had entered Mathlib by its version date); the residual version is the median of the residual of debt after
regressing it on ln|P|u and ln|S|w with fixed effects for the bins of field and entry period over all Mathlib theorems.
Intervals resample AI main theorems and human projects. At equal size (``equal_size``), the median over the AI main
theorems of each subsample, averaged over the subsamples, with the range of the central 95% of the subsamples.
"""

from __future__ import annotations

import numpy as np

from ctd import statistics
from ctd.analysis.called import equal_size
from ctd.analysis.called.inputs import Inputs
from ctd.statistics import interval

MEASURES = ("used", "used_residual")  # the median debt of the theorems called, and its residual after length


def debt_residual(layer: np.ndarray, y: np.ndarray, lnpu: np.ndarray, lnsw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residual of debt on ln|P|u and ln|S|w with stratum fixed effects, and the two coefficients."""
    demean = lambda a: a - (np.bincount(layer, a) / np.bincount(layer))[layer]  # noqa: E731
    X = np.stack([demean(lnpu), demean(lnsw)], 1)
    yy = demean(y)
    beta = np.linalg.lstsq(X, yy, rcond=None)[0]
    return yy - X @ beta, beta


def run(inputs: Inputs, subsamples: list[list[int]]) -> dict:
    """``subsamples``: the AI main theorems of each equal-size subsample (``equal_size.draws``)."""
    t = inputs.theorems
    layer = t.layer.astype("category").cat.codes.values
    delta = t.delta.values
    resid, _ = debt_residual(layer, delta, t.lnpu.values, t.lnsw.values)
    out = {"mathlib": {"median_delta": statistics.median(delta), "max_delta": float(delta.max())}}
    index = {n: i for i, n in enumerate(t.name)}

    units = inputs.openai_units
    calls_A = {u: equal_size.unit_calls(inputs, u) for u in units}
    pc = inputs.callers.project_calls  # only theorems entered by the project's version date
    calls_B = {u: np.unique([index[n] for n in pc.name[pc.repo == u] if n in index]).astype(int) for u in inputs.projects}

    def table(keys, calls):
        return {
            "used": np.array([statistics.median(delta[calls[u]]) for u in keys]),
            "used_residual": np.array([statistics.median(resid[calls[u]]) for u in keys]),
        }

    ka = [u for u in units if len(calls_A[u])]
    kb = [u for u in inputs.projects if len(calls_B[u])]
    TA, TB = table(ka, calls_A), table(kb, calls_B)
    out["units"] = {"openai": len(ka), "human": len(kb)}
    generator = statistics.rng("positions")
    for name in MEASURES:
        va, vb = TA[name], TB[name]
        ba = np.array([statistics.median(va[statistics.draw_blocks(generator, len(va))]) for _ in range(statistics.REPLICATES)])
        bb = np.array([statistics.median(vb[statistics.draw_blocks(generator, len(vb))]) for _ in range(statistics.REPLICATES)])
        ma, mb = statistics.median(va), statistics.median(vb)
        out[name] = {
            "openai": {"value": ma, "ci": interval(ba)},
            "human": {"value": mb, "ci": interval(bb)},
            "difference": {"value": ma - mb, "ci": interval(ba - bb)},
        }
    position = {u: i for i, u in enumerate(ka)}
    at_equal_size = []
    for drawn in subsamples:
        k = [position[units[i]] for i in drawn if units[i] in position]
        at_equal_size.append((statistics.median(TA["used"][k]), statistics.median(TA["used_residual"][k])))
    m = np.array(at_equal_size)
    out["used_equal_size"] = {key: {"value": float(m[:, i].mean()), "range": interval(m[:, i])} for i, key in enumerate(MEASURES)}
    out["points"] = {
        "openai": dict(zip(ka, TA["used"].tolist(), strict=True)),
        "human": dict(zip(kb, TB["used"].tolist(), strict=True)),
    }
    out["points_residual"] = {
        "openai": dict(zip(ka, TA["used_residual"].tolist(), strict=True)),
        "human": dict(zip(kb, TB["used_residual"].tolist(), strict=True)),
    }
    return out
