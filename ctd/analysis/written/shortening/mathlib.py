"""How maintenance changes the proofs of Mathlib theorems after they enter.

Paper: Results, "Shortening of proofs by revision" (second and third paragraphs: maintenance lowers the debt, the yearly
shortening of the proofs, the years it would take to close the gaps); Methods, "Revision of proofs" (second paragraph);
Fig. 5(b), (c).

Earlier versions of Mathlib cannot be compiled, so the length at each moment is the bare proof |P|b counted in the source
text (``measure/lean/source.py``), at entry, 23, 182, 365 and 730 days later and at the measured version; the measured
version is counted the same way, so both ends of every comparison are counted alike.

The theorems are those of the analysis of calls (``samples.mathlib.call_scope``: all of them entered at least two years
before the measured version), each followed from the commit that introduced it; those found at every moment with a
non-empty bare proof are kept. At each moment: the share of theorems whose bare proof is shorter or longer than at entry
and the total bare proof length relative to entry. A bare proof that becomes shorter by a factor r lowers the debt by
2 ln(1/r). Intervals resample the introducing commits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctd import statistics, tables
from ctd.statistics import interval
from ctd.workdir import Workdir

LATER = ("23", "182", "365", "730", "measured")
MOMENTS = ("entry", *LATER)
YEAR = 365.25 * 86400


def _summary(d: pd.DataFrame) -> dict:
    out = {}
    for m in LATER:
        out[m] = {
            "shorter": float((d[m] < d.entry).mean()),
            "longer": float((d[m] > d.entry).mean()),
            "total_ratio": float(d[m].sum() / d.entry.sum()),
        }
    out["debt_lowered"] = float(np.mean(2 * (np.log(d.entry) - np.log(d.measured))))
    return out


def run(work: Workdir, theorems: pd.DataFrame, gaps: dict[str, float]) -> dict:
    """``theorems``: the Mathlib theorems of the analysis of calls; ``gaps``: the ratios of written proof lengths between AI
    and human authors that revision would have to close."""
    revisions = tables.read(tables.MATHLIB_REVISIONS, work.tables)
    measured_time = revisions.time[revisions.moment == "measured"].iloc[0].timestamp()
    rows = revisions[revisions.name.isin(set(theorems.name))]
    lengths = rows.pivot(index="name", columns="moment", values="P_b").reindex(theorems.name)[list(MOMENTS)]
    found = {m: float(lengths[m].notna().mean()) for m in MOMENTS}
    kept = lengths.dropna()
    kept = kept[(kept > 0).all(axis=1)].astype(float)
    by_name = theorems.set_index("name")
    commit = by_name.commit.reindex(kept.index)
    years = (measured_time - by_name.ts.reindex(kept.index)) / YEAR
    out = {
        "theorems": len(theorems),
        "found": found,
        "kept": len(kept),
        "median_years_to_measured": statistics.median(years),
        "estimate": _summary(kept),
    }
    blocks = [g for _, g in kept.assign(commit=commit).groupby("commit")]
    generator = statistics.rng("shortening/mathlib")
    draws = [
        _summary(pd.concat([blocks[i] for i in statistics.draw_blocks(generator, len(blocks))]))
        for _ in range(statistics.REPLICATES)
    ]
    out["ci"] = {m: {k: interval([d[m][k] for d in draws]) for k in ("shorter", "longer", "total_ratio")} for m in LATER}
    out["ci"]["debt_lowered"] = interval([d["debt_lowered"] for d in draws])
    rate = -np.log(out["estimate"]["measured"]["total_ratio"]) / out["median_years_to_measured"]  # g per year
    fastest = -np.log(out["ci"]["measured"]["total_ratio"][0]) / out["median_years_to_measured"]
    out["shortening_per_year"] = float(1 - np.exp(-rate))
    out["years_to_close"] = {k: float(np.log(f) / rate) for k, f in gaps.items()}
    out["years_to_close_at_fastest_rate"] = {k: float(np.log(f) / fastest) for k, f in gaps.items()}
    statements = rows[rows.moment.isin(["entry", "measured"])].pivot(index="name", columns="moment", values="S_w")
    blame = tables.read(tables.MATHLIB_BLAME, work.tables).set_index("name").line_commits
    unchanged = [n for n in kept.index if n in blame.index and list(blame[n]) == [commit[n]]]
    same = [n for n in unchanged if statements.entry[n] == statements.measured[n] and kept.entry[n] == kept.measured[n]]
    out["unchanged_lines"] = {"theorems": len(unchanged), "same_counts": len(same)}
    return out
