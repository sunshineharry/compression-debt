"""The samples of the paper, de-identified, with basic statistics.

Paper: Methods, "Data", Table 2. Lengths are in tokens, coordinates in natural-log units; medians of the human samples
weight every project equally (the weights of a project's main results sum to one); brackets give the
interquartile range.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctd.analysis import library
from ctd.analysis.comparison import SAMPLES, human_main_results, openai_main_results, with_coordinates
from ctd.workdir import Workdir

LABELS = {"primary": "Human, primary sample", "extended": "Human, extended sample", "full": "Human, full sample"}


def _median(x, w) -> float:
    o = np.argsort(x)
    x, w = np.asarray(x, float)[o], np.asarray(w, float)[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, c[-1] / 2)])


def _quantile(x, w, q) -> float:
    o = np.argsort(x)
    x, w = np.asarray(x, float)[o], np.asarray(w, float)[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, c[-1] * q)])


def _row(label: str, df: pd.DataFrame, w, projects) -> dict:
    return {
        "sample": label,
        "projects": projects,
        "results": len(df),
        "fields": int(df.field.nunique()),
        "S_w": int(round(_median(df.S_w, w))),
        "P_w": int(round(_median(df.W, w))),
        "D": _median(df.D, w),
        "T": _median(df["T"], w),
        "delta": _median(df.delta, w),
        "delta_q1": _quantile(df.delta, w, 0.25),
        "delta_q3": _quantile(df.delta, w, 0.75),
    }


def table(work: Workdir) -> pd.DataFrame:
    openai = openai_main_results(work)
    rows = []
    a = with_coordinates(openai, human_main_results(work, "primary"))
    a = a[a["sample"] == "A"]
    rows.append(_row("OpenAI release", a, np.ones(len(a)), None))
    for sample in SAMPLES:
        b = with_coordinates(openai, human_main_results(work, sample))
        b = b[b["sample"] == "B"]
        rows.append(_row(LABELS[sample], b, b.weight.values, b.unit.nunique()))
    m = library.load(work).assign(W=lambda t: t.P_w)
    rows.append(_row("Mathlib theorems", m, np.ones(len(m)), None))
    return pd.DataFrame(rows).astype({"projects": "Int64"})
