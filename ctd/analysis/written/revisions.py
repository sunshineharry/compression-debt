"""Shortening of proofs by revision (Results; Methods, "Revision of proofs"; Fig. 5).

Review: a primary project's theorem matched by full name to Mathlib after its version date, statements within a factor 2,
proofs with their single-caller helpers (``P_w_own``); intervals resample projects. Maintenance: the bare proof of each
theorem of the analysis of calls in the source at entry, 23, 182, 365, 730 days later and measured; intervals resample
introducing commits. Release: theorems whose lengths changed between their adding commit and the latest commit.
"""

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ctd import statistics, tables
from ctd.analysis.data import AnalysisData
from ctd.analysis.written.comparison import SAME_MATHEMATICS, replicates

SAME_STATEMENT = 2.0
LATER = ("23", "182", "365", "730", "measured")
YEAR, DAY = 365.25 * 86400, 86400
Floats = NDArray[np.float64]


def matched(data: AnalysisData) -> pd.DataFrame:
    """The theorems of the primary projects found in Mathlib after the project's version date (Fig. 5(a))."""
    r = data.results
    ok = r["library"].isin(data.projects) & (r["kind"] == tables.THEOREM_KIND) & ~r["kernel_fallback"] & tables.not_sorry(r)
    r = tables.rows(r, ok)
    m = data.theorems.filter(items=["name", "entry_day", "S_w", "P_w_own"])
    x = r.filter(items=["library", "name", "S_w", "P_w_own"]).merge(m, on="name", suffixes=("_p", "_m"))
    x = tables.rows(x, x["entry_day"] > x["library"].map(data.versions.get))
    s_p, s_m = x["S_w_p"].to_numpy(), x["S_w_m"].to_numpy()
    same = np.maximum(s_p, s_m) < SAME_STATEMENT * np.minimum(s_p, s_m)  # the two state the same theorem
    x = tables.rows(x, same & (x["P_w_own_p"] > 0).to_numpy() & (x["P_w_own_m"] > 0).to_numpy())
    x = x.rename(columns={"library": "unit", "P_w_own_p": "proof_project", "P_w_own_m": "proof_mathlib"})
    return x.astype({"proof_project": float, "proof_mathlib": float}).sort_values(["unit", "name"], ignore_index=True)


def review(data: AnalysisData) -> dict[str, Any]:
    x = matched(data)
    ratio = (x["proof_mathlib"] / x["proof_project"]).to_numpy()
    changed, lowered = ratio != 1, 2 * np.log(1 / ratio)

    def stats(m: Floats) -> dict[str, float]:
        c = m * changed
        shorter = float((c * (ratio < 1)).sum() / c.sum()) if c.sum() else np.nan
        return {"shorter_share_of_changed": shorter, "median_ratio_of_changed": statistics.weighted_median(ratio, c)} | {
            "debt_lowered": float(np.average(lowered, weights=m))
        }

    point = stats(np.ones(len(x)))
    draws = [stats(m) for m in replicates(x["unit"].to_numpy(), "shortening/projects")]
    counts = {"same": ratio == 1, "shorter": ratio < 1, "longer": ratio > 1}
    points = {c: x[c].tolist() for c in ("proof_project", "proof_mathlib")}  # Fig. 5(a)
    return (
        {"theorems": len(x), "projects": len(set(x["unit"]))}
        | {k: int(np.count_nonzero(v)) for k, v in counts.items()}
        | {k: {"value": v, "ci": statistics.interval([d[k] for d in draws], label=k)} for k, v in point.items()}
        | {"review_factor": 1 / point["median_ratio_of_changed"], "points": points}
    )


def maintenance(data: AnalysisData, gaps: dict[str, float]) -> dict[str, Any]:
    t = tables.rows(data.theorems, data.theorems["in_scope"]).set_index("name")
    rev = data.mathlib_revisions
    measured_time = tables.rows(rev, rev["moment"] == "measured")["time"].astype("int64").to_numpy()[0] / 1000  # seconds
    rows = tables.rows(rev, rev["name"].isin(list(t.index)))
    lengths = rows.pivot(index="name", columns="moment", values="P_b").reindex(t.index).filter(items=["entry", *LATER])
    found = {m: float(np.mean(lengths[m].notna().to_numpy())) for m in lengths.columns}
    kept = lengths.dropna().astype(float)
    kept = tables.rows(kept, (kept > 0).all(axis=1))
    entry = kept["entry"].to_numpy()
    at = {k: kept[k].to_numpy() for k in LATER}
    support = np.maximum((t["P_w"] - t["P_b"]).reindex(kept.index).to_numpy(dtype=float), 0.0)

    def stats(m: Floats) -> dict[str, Any]:
        share = lambda x: float(np.average(x, weights=m))  # noqa: E731
        out: dict[str, Any] = {
            k: {"shorter": share(at[k] < entry), "longer": share(at[k] > entry), "total_ratio": (m * at[k]).sum() / (m @ entry)}
            for k in LATER
        }
        return out | {
            "debt_lowered": share(2 * (np.log(entry) - np.log(at["measured"]))),
            "debt_lowered_development": share(2 * (np.log(support + entry) - np.log(support + at["measured"]))),
        }

    estimate = stats(np.ones(len(kept)))
    draws = [stats(m) for m in replicates(t["commit"].reindex(kept.index).to_numpy(), "shortening/mathlib")]
    ci: dict[str, Any] = {k: {s: statistics.interval([d[k][s] for d in draws]) for s in estimate[k]} for k in LATER}
    for k in ("debt_lowered", "debt_lowered_development"):
        ci[k] = statistics.interval([d[k] for d in draws], label=k)
    years = statistics.median((measured_time - t["ts"].reindex(kept.index).to_numpy()) / YEAR)
    rate = -np.log(estimate["measured"]["total_ratio"]) / years  # g per year
    fastest = -np.log(ci["measured"]["total_ratio"][0]) / years
    statements = rows.pivot(index="name", columns="moment", values="S_w").reindex(kept.index)
    unchanged = t["unchanged"].reindex(kept.index).to_numpy(dtype=bool)  # lines untouched since the introducing commit
    same = (statements["entry"] == statements["measured"]).fillna(False).to_numpy(dtype=bool) & (at["measured"] == entry)  # alike
    same &= unchanged
    return {"theorems": len(kept), "found": found, "median_years_to_measured": years, "estimate": estimate, "ci": ci} | {
        "shortening_per_year": float(1 - np.exp(-rate)),
        "years_to_close": {k: float(np.log(f) / rate) for k, f in gaps.items()},
        "years_to_close_at_fastest_rate": {k: float(np.log(f) / fastest) for k, f in gaps.items()},
        "unchanged_lines": {"theorems": int(unchanged.sum()), "same_counts": int(same.sum())},
    }


def release(data: AnalysisData) -> dict[str, Any]:
    r = data.results
    files = ["lean/" + m.replace(".", "/") + ".lean" for m in set(tables.rows(r, r["library"] == "openai")["module"])]
    whole = data.openai_revisions
    found = tables.rows(whole, whole["path"].isin(files) & whole["P_b_latest"].notna())
    changed = (found["S_w_latest"] != found["S_w_added"]) | (found["P_b_latest"] != found["P_b_added"])
    latest, added = (whole[c].astype("int64").to_numpy() / 1000 for c in ("latest_time", "added_time"))
    days = (latest[0] - added.min()) / DAY  # from the first commit of the release to its latest
    return {"theorems": len(found), "changed": int(np.count_nonzero(changed)), "days": days}


def run(data: AnalysisData, comparison: dict[str, Any]) -> dict[str, Any]:
    """``comparison``: ``written.comparison.run``, whose gaps between AI and human authors revision would have to close."""
    gaps = {"same_field_and_statement_length": comparison["written_proof_ratio"]["same_field_and_third"]["value"]}
    gaps["same_unfolded_lengths"] = comparison["table_s5"][SAME_MATHEMATICS]["value"]
    return {"review": review(data), "maintenance": maintenance(data, gaps), "release": release(data)}
