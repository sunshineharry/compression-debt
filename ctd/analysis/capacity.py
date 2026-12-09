"""Review capacity: what OpenAI's release would ask of Mathlib's reviewers (Supplementary Appendix I, Fig. S5; Discussion).

Pull requests without bots per month and quarter, with and without the AI label. The release's proved non-auxiliary
declarations (helpers included) over the mean such declarations per merged pull request without AI outside the porting period
(feat, fix commits), and over the monthly human absorption of 2025-2026, give its size in pull requests and months.
"""

from typing import Any

import numpy as np
import pandas as pd

from ctd import statistics, tables
from ctd.analysis.data import PORTING_PERIOD, AnalysisData

FIRST_MONTH, REPORT_MONTH = "2025-01", "2026-10"
KEPT_TYPES = ("feat", "fix")  # other commit types mostly rename or move declarations
DAY = 86400


def monthly(prs: pd.DataFrame, a: pd.Timestamp, b: pd.Timestamp) -> dict[str, int]:
    """The pull requests of the month from ``a`` to ``b``."""
    created, closed, merged = prs["created"], prs["closed"], prs["merged"].notna().to_numpy()
    in_month = ((closed >= a) & (closed < b)).to_numpy()
    counts = {"arrivals": ((created >= a) & (created < b)).to_numpy(), "merged": in_month & merged}
    counts |= {"closed_unmerged": in_month & ~merged, "backlog": ((created < b) & (closed.isna() | (closed >= b))).to_numpy()}
    return {k: int(np.count_nonzero(v)) for k, v in counts.items()}


def days_to_merge(prs: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    quarters = prs.assign(quarter=prs["created"].dt.tz_convert(None).dt.to_period("Q").astype(str))
    for _, x in quarters.groupby(["ai_label", "quarter"]):  # without AI first, then by quarter
        merged = tables.rows(x, x["merged"].notna())
        days = ((merged["merged"] - merged["created"]).dt.total_seconds() / DAY).to_numpy()
        unmerged, half = int(np.count_nonzero(x["closed"].notna() & x["merged"].isna())), (len(x) + 1) // 2
        by_half = float(np.sort(days)[half - 1]) if len(days) >= half else None  # the days by which half had been merged
        rows.append(
            {"group": "AI-assisted" if x["ai_label"].iloc[0] else "without AI", "quarter": str(x["quarter"].iloc[0])}
            | {"submitted": len(x), "merged": len(merged), "median_days_to_merge": by_half}
            | {"merged_median_days": statistics.median(days) if len(days) else None}
            | {"closed_unmerged": unmerged, "closed_unmerged_share": unmerged / len(x)}
        )
    return rows


def run(data: AnalysisData) -> dict[str, Any]:
    n = len(pd.period_range(FIRST_MONTH, REPORT_MONTH, freq="M"))
    starts = pd.date_range(f"{FIRST_MONTH}-01", periods=n + 1, freq="MS", tz="UTC")  # month starts, and the end
    every = data.prs
    prs = tables.rows(every, ~every["bot"])
    groups = {"without AI": tables.rows(prs, ~prs["ai_label"]), "AI-assisted": tables.rows(prs, prs["ai_label"])}
    months = list(zip(starts[:-1], starts[1:], strict=True))
    series = {g: {a.strftime("%Y-%m"): monthly(p, a, b) for a, b in months} for g, p in groups.items()}
    r, e = data.results, data.entries
    counted = tables.rows(r, ~r["kernel_fallback"] & tables.not_sorry(r))
    oai = tables.rows(counted, counted["library"] == "openai")
    release = int((1 + oai["n_helpers"]).to_numpy().sum())
    ai = list(set(tables.rows(every, every["ai_label"] & every["merged"].notna())["number"]))
    day = e["time"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d")
    outside_porting = (day < PORTING_PERIOD[0]) | (day > PORTING_PERIOD[1])
    human = tables.rows(
        e, outside_porting & e["counted"] & e["commit_type"].isin(KEPT_TYPES) & e["pr"].notna() & ~e["pr"].isin(ai)
    )
    per_pr = len(human) / len(set(human["pr"]))
    recent = tables.rows(human, (human["time"] >= starts[0]) & (human["time"] < starts[-1]))
    per_month = len(recent) / len(months)
    report = {g: series[g][REPORT_MONTH] for g in groups}
    backlog = sum(x["backlog"] for x in report.values())
    submitted = tables.rows(prs, (prs["created"] >= starts[0]) & (prs["created"] < starts[-1]))
    return {
        "month": REPORT_MONTH, "report_month": report, "backlog_all": backlog, "release_declarations": release,
        "declarations_per_human_pull_request": per_pr, "pull_requests_equivalent": release / per_pr,
        "times_backlog": release / per_pr / backlog, "declarations_per_month": per_month,
        "months_at_recent_rate": release / per_month, "monthly": series, "days_to_merge_by_quarter": days_to_merge(submitted),
    }
