"""The Mathlib theorems that the use analysis reads, with coordinates, entry date and control layer.

Paper: Methods, "Calls by each group of authors" and "Association between compression debt and being called". A theorem
is kept if it is a theorem without ``sorry`` or kernel fallback, has a known introducing commit and a positive |P|w.
Entry date is the commit time in Rome. The control layer of a theorem is its field group x period of entry; the porting
period (October 2022 to July 2023) is one period and everything before it another, the rest are quarters.
"""

from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from ctd import tables
from ctd.analysis.coordinates import lengths
from ctd.analysis.coordinates.coordinates import coordinates, log_length
from ctd.workdir import Workdir

PORTING_PERIOD = (
    "2022-10-01",
    "2023-07-31",
)  # Lean 3 to Lean 4 port: 24-655 porting commits a month, at most 4 outside
TIME_ZONE = "Europe/Rome"


def call_scope(library: pd.DataFrame, cutoff: str) -> pd.Series:
    """The theorems of the analysis of calls (Methods, "Association between compression debt and being called"): entered
    no later than ``cutoff`` (the 25th percentile of the primary projects' version dates), outside the porting period."""
    return (library.entry_day <= cutoff) & (library.period != "porting")


@functools.cache
def load(work: Workdir) -> pd.DataFrame:
    r = tables.read(tables.RESULTS, work.tables, filters=[("library", "==", "mathlib"), ("kind", "==", "thm")])
    r = r[~r.kernel_fallback & ~r.sorry.fillna(False).astype(bool)]
    e = tables.read(tables.MATHLIB_ENTRIES, work.tables, columns=["name", "commit", "time"])
    m = r.merge(e, on="name", how="inner")
    m["P_w"] = m.name.map(lengths.of_library(work, "mathlib", m.name))
    bare = lengths.bare_proofs(work, ["mathlib"])
    m["P_b"] = [bare[("mathlib", n)] for n in m.name]
    m = m[m.P_w > 0].reset_index(drop=True).astype({"P_w": "int64"})
    c = coordinates(m.S_w, m.S_u, m.P_u, m.P_w)
    m = pd.concat([m, c], axis=1)
    m["lnsw"], m["lnpu"] = log_length(m.S_w), log_length(m.P_u)
    m["date"] = m.time.dt.tz_convert(TIME_ZONE)
    day = m.date.dt.strftime("%Y-%m-%d")
    early, port = PORTING_PERIOD
    m["entry_day"] = day
    m["period"] = np.where(
        day < early,
        "early",
        np.where(day <= port, "porting", m.date.dt.year.astype(str) + "Q" + m.date.dt.quarter.astype(str)),
    )
    m["layer"] = m.field + "|" + m.period
    m["ts"] = m.time.astype("int64") // 10**9 if str(m.time.dtype).endswith("[s, UTC]") else m.time.map(lambda t: t.timestamp())
    return m
