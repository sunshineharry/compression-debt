"""Review capacity: pull requests arrive in Mathlib faster than they are merged.

Paper: Discussion, "Digestion and review capacity"; Supplementary Section "Review capacity", Fig. S7.

Counts are per calendar month of non-bot pull requests: arrivals (created), merges (closed as merged) and the backlog
at the end of the month. One OpenAI release is converted into pull requests at the mean number of results that a
merged human pull request introduces.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctd import tables
from ctd.workdir import Workdir

REPORT_MONTH = "2026-10"


def monthly(prs: pd.DataFrame, month: str, end: pd.Timestamp) -> dict:
    a = pd.Period(month).start_time.tz_localize("UTC")
    b = min((pd.Period(month) + 1).start_time.tz_localize("UTC"), end)
    arrivals = prs[(prs.created >= a) & (prs.created < b)]
    closed = prs[(prs.closed >= a) & (prs.closed < b)]
    return {
        "arrivals": len(arrivals),
        "merged": int(closed.merged.notna().sum()),
        "backlog": int(((prs.created < b) & (prs.closed.isna() | (prs.closed >= b))).sum()),
    }


def run(work: Workdir) -> dict:
    everything = tables.read(tables.MATHLIB_PRS, work.tables)
    prs = everything[~everything.bot]
    end = prs.created.max()
    human, ai = prs[~prs.ai_label], prs[prs.ai_label]
    h, a = monthly(human, REPORT_MONTH, end), monthly(ai, REPORT_MONTH, end)
    introduced = tables.read(tables.PULL_REQUEST_RESULTS, work.tables)
    labelled = set(everything.number[everything.ai_label])  # pull requests before 2025 are not in the AI-label records
    per_pr = introduced[~introduced.number.isin(labelled)].results  # bots included: they introduce results too
    openai_results = int(
        len(tables.read(tables.RESULTS, work.tables, columns=["library"], filters=[("library", "==", "openai")]))
    )
    prs_equivalent = openai_results / float(per_pr.mean())
    backlog, merged = h["backlog"] + a["backlog"], h["merged"] + a["merged"]
    return {
        "month": REPORT_MONTH,
        "human": h,
        "ai": a,
        "openai_results": openai_results,
        "results_per_human_pr": float(per_pr.mean()),
        "prs_equivalent": prs_equivalent,
        "backlog_all": backlog,
        "merged_all": merged,
        "times_backlog": int(np.round(prs_equivalent / backlog)),
        "years_of_merging": prs_equivalent / merged / 12,
    }
