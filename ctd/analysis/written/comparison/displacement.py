"""Displacement between AI and human main theorems.

Paper: Methods, "Displacement between AI and human main theorems", Eq. (displacement); Results, "Compression debt of the
main theorems written by AI authors"; Supplementary Appendices G and H, Tables S3 and S4.

Bins are field group x third of |S|w (thirds over both samples together; a bin with fewer than three main theorems on
either side is merged into one bin of its field). The displacement of a coordinate is the average, over the bins that
hold both samples and weighted by the AI authors' share, of the difference of weighted medians. Intervals resample
human projects and AI main theorems as whole blocks (``statistics``).

Table S4 has the baseline and six alternatives for each human sample: another way of unfolding, only recent versions of
Lean, the written length over the whole project, statements of five tokens or fewer removed, bins by unfolded statement
length, and the AI main theorems of one paper resampled together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctd import statistics
from ctd.analysis.samples.census import SAMPLES
from ctd.analysis.samples.main_theorems import human_main_results, openai_main_results, with_coordinates
from ctd.statistics import weighted_median
from ctd.workdir import Workdir

COORDINATES = ["delta", "tau", "D", "T", "L"]
SHORT_STATEMENT = 5  # Results: OpenAI's release often states a main theorem through its own definitions
MIN_RESULTS = 3
RECENT_LEAN_MINOR = 27  # Table S4, "Recent versions of Lean only": toolchain v4.27 or later


def thirds(reference) -> np.ndarray:
    """The cuts between the thirds (33rd and 67th percentiles) of a length over both samples together."""
    return np.quantile(reference, [1 / 3, 2 / 3])


def third_of(cuts: np.ndarray, length) -> np.ndarray:
    """The third (0, 1 or 2) each length falls in."""
    return np.searchsorted(cuts, length, side="right")


def assign_strata(t: pd.DataFrame, length: str = "S_w") -> pd.DataFrame:
    third = pd.Series(third_of(thirds(t[length]), t[length]), index=t.index)
    t = t.assign(third=third, stratum=t.field + "|" + third.astype(str))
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


def resample(blocks: dict[str, list[pd.DataFrame]], generator: np.random.Generator) -> pd.DataFrame:
    """One bootstrap replicate: the AI main theorems and the human projects (their blocks) each drawn with replacement."""
    return pd.concat([blocks[s][i] for s in "AB" for i in statistics.draw_blocks(generator, len(blocks[s]))])


def blocks_of(t: pd.DataFrame) -> dict[str, list[pd.DataFrame]]:
    """The blocks of each sample: a unit (an AI main theorem, a human project) with all its rows."""
    return {s: [g for _, g in t[t["sample"] == s].groupby("unit")] for s in "AB"}


def interval(t: pd.DataFrame, generator: np.random.Generator) -> dict:
    point = displacement(t)
    blocks = blocks_of(t)
    x = pd.DataFrame([displacement(resample(blocks, generator)) for _ in range(statistics.REPLICATES)])
    out = {c: {"point": float(point[c]), "ci": statistics.interval(x[c])} for c in COORDINATES}
    out["n"] = t.groupby("sample").unit.nunique().to_dict()
    out["rows"] = t.groupby("sample").size().to_dict()
    return out


def readings(openai: pd.DataFrame, human: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Baseline and the first three alternatives of Table S4."""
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
        s: {c: float(weighted_median(g[c].values, g.weight.values)) for c in ["D", "T", "C", "delta", "tau", "L"]}
        | {"ln_P_w": float(weighted_median(np.log(g.W.values), g.weight.values))}
        for s, g in base.groupby("sample")
    }
    return out


def further_readings(openai: pd.DataFrame, human: pd.DataFrame, rng: np.random.Generator) -> dict:
    """The last three rows of Table S4."""
    base = assign_strata(with_coordinates(openai, human))
    frames = {
        "short_statements_removed": lambda: assign_strata(
            with_coordinates(openai[openai.S_w > SHORT_STATEMENT], human[human.S_w > SHORT_STATEMENT])
        ),
        "bins_unfolded_statement": lambda: assign_strata(base, "S_u"),
        "papers_resampled": lambda: base.assign(unit=base.paper),
    }
    return {name: interval(make(), rng) for name, make in frames.items()}


def run(work: Workdir, sample: str) -> dict:
    """Table S4 for one human sample (primary, extended or full); the seven readings draw in turn from one stream."""
    if sample not in SAMPLES:
        raise ValueError(f"unknown sample {sample}")
    openai, human = openai_main_results(work), human_main_results(work, sample)
    generator = statistics.rng(f"displacement/{sample}")
    return readings(openai, human, generator) | further_readings(openai, human, generator)
