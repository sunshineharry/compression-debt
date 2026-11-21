"""Shape displacement of OpenAI's main results from those of human projects.

Paper: Methods, "Shape displacement", Eq. (eq:disp); Results, Fig. 4a-e; Supplementary Table S1.

Strata are field group x tercile of |S|w (terciles over both samples together; a stratum with fewer than three
results on either side is merged into one stratum of its field). The displacement of a coordinate is the average,
over the strata that hold both samples and weighted by OpenAI's share, of the difference of weighted medians.
Intervals are the 2.5th and 97.5th percentiles over bootstrap replicates that resample projects and OpenAI results
as whole blocks. The readings of Table S1 are the baseline and three alternative definitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctd.analysis.comparison import SAMPLES, human_main_results, openai_main_results, with_coordinates
from ctd.workdir import Workdir

REPLICATES = 2000
SEED = 20261031  # seeds one stream per sample; the four readings of a sample draw from it in turn
COORDINATES = ["delta", "tau", "D", "T", "L", "delta0"]
MIN_RESULTS = 3
RECENT_LEAN_MINOR = 27  # Table S1, "Recent versions of Lean only": toolchain v4.27 or later


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(x)
    x, w = x[order], w[order]
    cum = np.cumsum(w)
    return x[np.searchsorted(cum, cum[-1] / 2)]


def assign_strata(t: pd.DataFrame) -> pd.DataFrame:
    cuts = np.quantile(t.S_w, [1 / 3, 2 / 3])
    t = t.assign(stratum=t.field + "|" + pd.Series(np.searchsorted(cuts, t.S_w, side="right"), index=t.index).astype(str))
    counts = t.groupby(["stratum", "sample"]).size().unstack(fill_value=0)
    sparse = counts.index[counts.min(axis=1) < MIN_RESULTS]
    t.loc[t.stratum.isin(sparse), "stratum"] = t.field + "|all"
    return t


def displacement(t: pd.DataFrame) -> dict[str, float]:
    share = t[t["sample"] == "A"].groupby("stratum").weight.sum()
    share = share / share.sum()
    cells = {k: v for k, v in t.groupby(["stratum", "sample"])}
    out = {}
    for c in COORDINATES:
        total = norm = 0.0
        for stratum, w in share.items():
            a, b = cells.get((stratum, "A")), cells.get((stratum, "B"))
            if a is None or b is None:
                continue
            total += w * (weighted_median(a[c].values, a.weight.values) - weighted_median(b[c].values, b.weight.values))
            norm += w
        out[c] = total / norm if norm else np.nan
    return out


def interval(t: pd.DataFrame, rng: np.random.Generator) -> dict:
    point = displacement(t)
    blocks = {s: [g for _, g in t[t["sample"] == s].groupby("unit")] for s in "AB"}
    draws = []
    for _ in range(REPLICATES):
        picked = [blocks[s][i] for s in "AB" for i in rng.integers(len(blocks[s]), size=len(blocks[s]))]
        draws.append(displacement(pd.concat(picked)))
    x = pd.DataFrame(draws)
    out = {c: {"point": float(point[c]), "ci": [float(x[c].quantile(0.025)), float(x[c].quantile(0.975))]} for c in COORDINATES}
    out["n"] = t.groupby("sample").unit.nunique().to_dict()
    out["rows"] = t.groupby("sample").size().to_dict()
    return out


def readings(openai: pd.DataFrame, human: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Baseline and the three alternative definitions of Table S1, drawn from one random stream in this order."""
    recent = human.toolchain.str.extract(r"v4\.(\d+)")[0].astype(float) >= RECENT_LEAN_MINOR
    frames = {
        "baseline": with_coordinates(openai, human),
        "alternative_unfolding": with_coordinates(openai, human, marginal=True),
        "recent_lean": with_coordinates(openai, human[recent]),
        "whole_project": with_coordinates(openai, human, written="P_w_all"),
    }
    out = {name: interval(assign_strata(t), rng) for name, t in frames.items()}
    base = frames["baseline"]
    out["medians"] = {
        s: {c: float(weighted_median(g[c].values, g.weight.values)) for c in ["D", "T", "C", "delta", "tau", "L", "delta0"]}
        | {"ln_P_w": float(weighted_median(np.log(g.W.values), g.weight.values))}
        for s, g in base.groupby("sample")
    }
    return out


def run(work: Workdir, sample: str) -> dict:
    """Readings for one human sample (primary, extended or full)."""
    if sample not in SAMPLES:
        raise ValueError(f"unknown sample {sample}")
    return readings(openai_main_results(work), human_main_results(work, sample), np.random.default_rng(SEED))
