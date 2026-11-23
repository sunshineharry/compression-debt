"""How much the OpenAI release itself has been revised.

Paper: Results, "Shortening of proofs by revision" (last paragraph); Methods, "Revision of proofs" (last sentence).
Earlier versions cannot be compiled, so, as for Mathlib's revisions (``mathlib.py``), lengths are the written statement
and the bare proof |P|b counted in the source text.

The theorems are those of the measured version in the files that the measurement covers (the modules of the main
theorems' import closures). A theorem changed length when its statement or bare proof has a different length at the
latest commit of the release than in the commit that added it; a theorem not found at the latest commit is not counted.
"""

from __future__ import annotations

import pandas as pd

from ctd import tables
from ctd.workdir import Workdir

DAY = 86400


def run(work: Workdir) -> dict:
    modules = tables.read(tables.RESULTS, work.tables, columns=["library", "module"], filters=[("library", "==", "openai")])
    files = {"lean/" + m.replace(".", "/") + ".lean" for m in modules.module.unique()}
    whole = tables.read(tables.OPENAI_REVISIONS, work.tables)
    days = (whole.latest_time.iloc[0] - whole.added_time.min()).total_seconds() / DAY  # first commit to latest commit
    r = whole[whole.path.isin(files)]
    found = r[r.P_b_latest.notna()]
    changed = (found.S_w_latest != found.S_w_added) | (found.P_b_latest != found.P_b_added)
    return {
        "files": len(files),
        "theorems": len(found),
        "not_found_at_latest": int(len(r) - len(found)),
        "changed": int(pd.Series(changed).sum()),
        "days": round(days),
    }
