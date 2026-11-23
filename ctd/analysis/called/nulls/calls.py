"""Acyclic null model for reuse: each call is rewired to a random theorem that was available to the caller.

Paper: Methods, "Null models"; Results, "Fewer calls to theorems with high compression debt" (none of 1,000 random acyclic
graphs reproduces the observed association); Supplementary Appendix C; gray rectangles of Fig. 2(b).

Every call from a caller to a theorem of the analysis is rewired to a random theorem of the same field group that the
caller could have called, keeping each caller's number of calls (new targets of one caller are distinct):

- Mathlib contributors (a caller is a declaration): theorems that come earlier in the library's fixed order
  (``acyclic.rank``) and share no author with the caller; in the version ordered by entry date, theorems that entered
  before the caller, its calls to theorems that entered later keeping their targets;
- AI authors (a caller is a file): every theorem of the analysis;
- human authors (a caller is a file of a project): theorems that had entered Mathlib by the project's version date.

When there are fewer candidates than calls, the surplus calls keep their target. On each graph the logit of Eq. (logit) is
refitted with the lengths held fixed and without them; the one-sided p value is (r + 1) / (n + 1), where r counts the
graphs whose slope is at most the observed one (Eq. pvalue).
"""

from __future__ import annotations

import logging
import random
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ctd import fields, statistics, tables
from ctd.analysis.called import association
from ctd.analysis.called import callers as callers_
from ctd.analysis.called.inputs import Inputs
from ctd.analysis.called.nulls import acyclic
from ctd.statistics import child_seeds, interval
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)


_plans: dict = {}
_ctx: dict = {}
_n = 0


def _edges(work: Workdir, inputs: Inputs, scope: pd.DataFrame) -> dict:
    index = {n: i for i, n in enumerate(scope.name)}
    written = callers_.written_names(work)
    pairs = callers_.other_author_pairs(work, inputs.theorems.name, written)[["caller", "callee"]].drop_duplicates()
    pairs = pairs[pairs.callee.isin(index)]
    edges = {"other": pairs.groupby("caller").callee.apply(lambda s: [index[x] for x in s]).to_dict()}
    openai = written[(written.library == "openai") & written.caller.isna()][["module", "callee"]].drop_duplicates()
    openai = openai[openai.callee.isin(index)]
    edges["openai"] = openai.groupby("module").callee.apply(lambda s: [index[x] for x in s]).to_dict()
    calls = inputs.callers.project_calls  # only theorems entered by the project's version date
    calls = calls[calls.name.isin(index)]
    edges["projects"] = {k: [index[x] for x in g["name"]] for k, g in calls.groupby(["repo", "module"])}
    return edges


MODES = ("order", "date")  # the fixed order of the library (main null model); strict entry dates (sensitivity)


def _candidates(work: Workdir, inputs: Inputs, scope: pd.DataFrame, edges: dict, mode: str) -> dict:
    """For each line, caller and field group: the calls to rewire, the theorems they may go to, and the calls left over.

    In the main null model (``order``) a Mathlib caller may call the theorems before it in the library's fixed order. In the
    sensitivity version (``date``) it may call the theorems that entered before it; its calls to theorems that entered later
    keep their targets.
    """
    entries = tables.read(tables.MATHLIB_ENTRIES, work.tables, columns=["name", "time", "author_ids"]).set_index("name")
    declared = set(tables.read(tables.DECLARATIONS, work.tables, columns=["name"]).name)
    entry_time = {n: t.timestamp() for n, t in entries.time[entries.index.isin(declared)].items()}
    position = acyclic.rank(work, entry_time)
    authors = entries.author_ids.map(frozenset)
    field = scope.field.map({f: i for i, f in enumerate(fields.FIELD_ORDER)}).values
    by_field = {g: np.nonzero(field == g)[0] for g in range(len(fields.FIELD_ORDER))}
    scope_rank = np.array([position.get(n, -1) for n in scope.name])
    scope_time = scope.ts.values.astype(float)
    scope_authors = [authors.get(n, frozenset()) for n in scope.name]
    known = np.array([bool(a) for a in scope_authors])
    holders: dict[int, list[int]] = {}
    for i, a in enumerate(scope_authors):
        for x in a:
            holders.setdefault(x, []).append(i)
    entry = scope.entry_day.values
    version_ok = {r: entry <= inputs.versions.get(r, "") for r in inputs.projects}
    plans = {}
    for line, calls in edges.items():
        plan = []
        for caller, targets in calls.items():
            targets = sorted(set(targets))
            kept: list[int] = []
            shared, before, entered = set(), -1, np.nan  # only other Mathlib authors have an author set and a position
            if line == "other":
                shared = {j for x in authors.get(caller, frozenset()) for j in holders.get(x, [])}
                if mode == "date":
                    entered = entry_time.get(caller, np.nan)
                    kept = [t for t in targets if not scope_time[t] < entered]
                    targets = [t for t in targets if scope_time[t] < entered]
                else:
                    before = position.get(caller, -1)
            for g in set(field[targets]):
                same_field = [t for t in targets if field[t] == g]
                cand = by_field[g]
                if line == "other":
                    earlier = scope_time[cand] < entered if mode == "date" else scope_rank[cand] < before
                    cand = cand[known[cand] & earlier]
                    cand = cand[[j not in shared for j in cand]] if shared else cand
                elif line == "projects":
                    cand = cand[version_ok[caller[0]][cand]]
                plan.append((same_field, cand, max(0, len(same_field) - len(cand))))
            if kept:
                plan.append((kept, None, 0))
        plans[line] = plan
    return plans


def _graph(task: tuple[str, int]) -> tuple[str, dict]:
    mode, seed = task
    rnd = random.Random(seed)
    slopes = {}
    for line, plan in _plans[mode].items():
        y = np.zeros(_n, bool)
        for targets, cand, short in plan:
            if cand is None or len(cand) == 0:
                y[targets] = True
                continue
            k = len(targets) - short
            chosen: set = set()
            if k > 0.5 * len(cand):
                chosen = set(rnd.sample(list(cand), k))
            else:
                while len(chosen) < k:
                    chosen.add(cand[rnd.randrange(len(cand))])
            y[list(chosen)] = True
            if short:
                y[targets[k:]] = True
        slopes[line] = _slopes(y)
    return mode, slopes


def _slopes(y: np.ndarray) -> dict[str, float]:
    """Slope of debt with the two lengths held fixed (Eq. logit) and alone (the unadjusted model)."""
    return {"adjusted": association.adjusted_slope(_ctx, y), "unadjusted": association.unadjusted_slope(_ctx, y)}


def run(work: Workdir, inputs: Inputs, graphs: int = statistics.GRAPHS) -> dict:
    """Observed slopes against the slopes of ``graphs`` random acyclic graphs, for both orders and both models."""
    global _n
    t = inputs.theorems
    scope, ctx = association.build_scope(t, t.y_other, t.y_openai, t.y_projects, inputs.version_p25)
    edges = _edges(work, inputs, scope)
    for line, col in association.LINES.items():  # the edges must give back the observed called-theorem vectors
        called = np.zeros(len(scope), bool)
        for targets in edges[line].values():
            called[targets] = True
        if not (called == scope[col].values).all():
            raise ValueError(
                f"the {line} edges do not reproduce the called theorems ({int((called != scope[col].values).sum())} differ)"
            )
    _ctx.update(ctx)
    _n = len(scope)
    observed = {line: _slopes(ctx["y"][line]) for line in association.LINES}
    for mode in MODES:
        _plans[mode] = _candidates(work, inputs, scope, edges, mode)
    seeds = {m: [int(s.generate_state(1)[0]) for s in child_seeds(f"null/calls/{m}", graphs)] for m in MODES}
    tasks = [(m, seeds[m][g]) for m in MODES for g in range(graphs)]
    with Pool(statistics.WORKERS) as pool:
        draws = pool.map(_graph, tasks, chunksize=1)
    out: dict = {"graphs": graphs}
    for mode in MODES:
        out[mode] = {}
        for model in ("adjusted", "unadjusted"):
            out[mode][model] = {}
            for line in association.LINES:
                v = np.array([d[line][model] for m, d in draws if m == mode])
                finite = v[np.isfinite(v)]
                row = {"p_below_null": (int((finite <= observed[line][model]).sum()) + 1) / (len(finite) + 1)}
                if model == "adjusted":  # odds ratios per doubling of the written proof length (Fig. 2(b), Appendix C)
                    odds = np.array([association.per_doubling(ctx, x) for x in finite])
                    row |= {
                        "observed": association.per_doubling(ctx, observed[line][model]),
                        "null_mean": float(odds.mean()),
                        "null_range": interval(odds),
                    }
                out[mode][model][line] = row
    logger.info("null of calls: %s", {m: out[m]["adjusted"] for m in MODES})
    return out
