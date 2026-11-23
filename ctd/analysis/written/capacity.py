"""Review capacity: what OpenAI's release would ask of Mathlib's reviewers.

Paper: Supplementary Appendix I and Fig. S6; Discussion (the release as roughly 41,000 pull requests, 15 times the backlog).

Pull requests are counted per calendar month without bots: arrivals (created), merges (closed as merged) and the backlog
of open pull requests at the end of the month, separately for pull requests with and without the AI label. The median
days to merge of the pull requests submitted in a quarter is the time by which half of them had been merged; it is not
reached when fewer than half of them had been merged at the retrieval.

The results that a human pull request adds are counted in the entries of the measured Mathlib (feat and fix commits);
the release's results, divided by their mean per pull request, give its size in pull requests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctd import tables
from ctd.workdir import Workdir

REPORT_MONTH = "2026-10"
FIRST_MONTH = "2025-01"
KEPT_TYPES = ("feat", "fix")  # other commit types mostly rename or move declarations
DAY = 86400


def monthly(prs: pd.DataFrame, month: str, end: pd.Timestamp) -> dict:
    a = pd.Period(month).start_time.tz_localize("UTC")
    b = min((pd.Period(month) + 1).start_time.tz_localize("UTC"), end)
    arrivals = prs[(prs.created >= a) & (prs.created < b)]
    closed = prs[(prs.closed >= a) & (prs.closed < b)]
    merged = int(closed.merged.notna().sum())
    return {
        "arrivals": len(arrivals),
        "merged": merged,
        "closed_unmerged": len(closed) - merged,
        "backlog": int(((prs.created < b) & (prs.closed.isna() | (prs.closed >= b))).sum()),
    }


def median_days_to_merge(days_merged: np.ndarray, submitted: int) -> float | None:
    """The days by which half of the ``submitted`` pull requests had been merged; None if fewer than half were merged."""
    k = (submitted + 1) // 2  # the smallest number of merged pull requests that is at least half
    return float(np.sort(days_merged)[k - 1]) if len(days_merged) >= k else None


def days_to_merge(prs: pd.DataFrame) -> list[dict]:
    p = prs[prs.created >= pd.Timestamp(FIRST_MONTH + "-01", tz="UTC")]
    rows = []
    quarter_of = p.created.dt.tz_convert(None).dt.to_period("Q").astype(str)
    for key, x in p.groupby([p.ai_label, quarter_of]):
        ai, quarter = key  # type: ignore[misc]
        merged = x[x.merged.notna()]
        days = ((merged.merged - merged.created).dt.total_seconds() / DAY).values
        rows.append(
            {
                "group": "AI-assisted" if ai else "without AI",
                "quarter": quarter,
                "submitted": len(x),
                "merged": len(merged),
                "median_days_to_merge": median_days_to_merge(days, len(x)),
            }
        )
    return rows


def per_pull_request(work: Workdir, prs: pd.DataFrame) -> float:
    """Mean number of results that a merged pull request without AI assistance introduced and Mathlib still has.

    Counted from the entries of the measured Mathlib: the results (not generated ones) whose introducing commit is a feat or
    fix commit of that pull request. A result deleted later is not found in the measured version and is not counted.
    """
    results = tables.read(
        tables.RESULTS, work.tables, columns=["library", "name", "kernel_fallback"], filters=[("library", "==", "mathlib")]
    )
    entries = tables.read(tables.MATHLIB_ENTRIES, work.tables, columns=["name", "pr", "commit_type"])
    s = entries[entries.name.isin(set(results.name[~results.kernel_fallback]))]
    ai = set(prs.number[prs.ai_label & prs.merged.notna()])
    human = s[s.commit_type.isin(KEPT_TYPES) & s.pr.notna() & ~s.pr.isin(ai)]
    return float(human.groupby("pr").size().mean())


def run(work: Workdir) -> dict:
    everything = tables.read(tables.MATHLIB_PRS, work.tables)
    prs = everything[~everything.bot]
    end = prs.created.max()
    groups = {"without AI": prs[~prs.ai_label], "AI-assisted": prs[prs.ai_label]}
    months = [str(m) for m in pd.period_range(FIRST_MONTH, end.strftime("%Y-%m"), freq="M")]
    series = {g: {m: monthly(p, m, end) for m in months} for g, p in groups.items()}
    release = len(tables.read(tables.RESULTS, work.tables, columns=["library"], filters=[("library", "==", "openai")]))
    per_pr = per_pull_request(work, everything)
    report = {g: series[g][REPORT_MONTH] for g in groups}
    backlog = sum(r["backlog"] for r in report.values())
    equivalent = release / per_pr
    return {
        "month": REPORT_MONTH,
        "report_month": report,
        "backlog_all": backlog,
        "release_declarations": release,
        "declarations_per_human_pull_request": per_pr,
        "pull_requests_equivalent": equivalent,
        "times_backlog": equivalent / backlog,
        "monthly": series,
        "days_to_merge_by_quarter": days_to_merge(prs),
    }
