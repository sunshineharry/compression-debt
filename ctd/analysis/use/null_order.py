"""Null model of use that keeps the library acyclic: each call is rewired to a random earlier theorem.

Paper: Methods, "Null models"; Results ("None of 1,000 random graphs reaches the observed association") and
Supplementary Section "Acyclic null model for use".

Every call from a caller to a theorem of the scope is rewired to a random theorem of the same field that the caller
could have called, keeping each caller's number of calls (new targets of one caller are distinct):

- other Mathlib authors: theorems that come earlier in the library's fixed order (``acyclic.rank``), whose introducing
  commit has known authors disjoint from the caller's;
- OpenAI: every theorem of the scope;
- projects: theorems that had entered Mathlib by the project's version date.

When there are fewer candidates than calls, the surplus calls keep their original target. The statistic on each random
graph is the adjusted slope of debt of ``odds``; the empirical one-sided p value is (r + 1) / (n + 1), where r counts
the random graphs whose slope is at most the observed one (Eq. eq:p).
"""

from __future__ import annotations

import logging
import random
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ctd import fields, tables
from ctd.analysis.use import acyclic, odds
from ctd.analysis.use import callers as callers_
from ctd.analysis.use.inputs import Inputs
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

SEED = 20261105
GRAPHS = 1000
WORKERS = 7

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
    entry = dict(zip(inputs.theorems.name, inputs.theorems.entry_day, strict=True))
    calls = inputs.callers.project_calls
    valid = calls[calls.name.isin(entry)].drop_duplicates(["repo", "name"])
    valid = valid[[entry[n] <= inputs.versions.get(r, "") for r, n in zip(valid.repo, valid.name, strict=True)]]
    valid = valid[valid.name.isin(index)][["repo", "name"]]
    modules = calls.merge(valid, on=["repo", "name"])
    edges["projects"] = {k: [index[x] for x in g.name] for k, g in modules.groupby(["repo", "module"])}
    return edges


def _candidates(work: Workdir, inputs: Inputs, scope: pd.DataFrame, edges: dict) -> dict:
    entries = tables.read(tables.MATHLIB_ENTRIES, work.tables, columns=["name", "time", "author_ids"]).set_index("name")
    declared = set(tables.read(tables.DECLARATIONS, work.tables, columns=["name"]).name)
    entry_time = {n: t.timestamp() for n, t in entries.time[entries.index.isin(declared)].items()}
    position = acyclic.rank(work, entry_time)
    authors = entries.author_ids.map(frozenset)
    field = scope.field.map({f: i for i, f in enumerate(fields.FIELD_ORDER)}).values
    by_field = {g: np.nonzero(field == g)[0] for g in range(len(fields.FIELD_ORDER))}
    scope_rank = np.array([position.get(n, -1) for n in scope.name])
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
            shared, before = set(), -1  # only other Mathlib authors have an author set and a position
            if line == "other":
                shared = {j for x in authors.get(caller, frozenset()) for j in holders.get(x, [])}
                before = position.get(caller, -1)
            for g in set(field[targets]):
                same_field = [t for t in targets if field[t] == g]
                cand = by_field[g]
                if line == "other":
                    cand = cand[known[cand] & (scope_rank[cand] < before)]
                    cand = cand[[j not in shared for j in cand]] if shared else cand
                elif line == "projects":
                    cand = cand[version_ok[caller[0]][cand]]
                plan.append((same_field, cand, max(0, len(same_field) - len(cand))))
        plans[line] = plan
    return plans


def _graph(seed: int) -> dict:
    rnd = random.Random(seed)
    slopes = {}
    for line, plan in _plans.items():
        y = np.zeros(_n, bool)
        for targets, cand, short in plan:
            if len(cand) == 0:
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
        slopes[line] = odds.adjusted_slope(_ctx, y)
    return slopes


def run(work: Workdir, inputs: Inputs, graphs: int = GRAPHS) -> dict:
    global _n
    y_projects = inputs.theorems.name.isin(
        odds.called_by_projects(inputs.theorems, inputs.callers.project_calls, inputs.versions)
    )
    scope, ctx = odds.build_scope(
        inputs.theorems, inputs.callers.n_other > 0, inputs.callers.n_openai > 0, y_projects, inputs.version_p25
    )
    edges = _edges(work, inputs, scope)
    for line, col in odds.LINES.items():  # the edges must give back the observed called-theorem vectors
        called = np.zeros(len(scope), bool)
        for targets in edges[line].values():
            called[targets] = True
        if not (called == scope[col].values).all():
            raise ValueError(
                f"the {line} edges do not reproduce the called theorems ({int((called != scope[col].values).sum())} differ)"
            )
    observed = {line: odds.adjusted_slope(ctx, ctx["y"][line]) for line in odds.LINES}
    _plans.update(_candidates(work, inputs, scope, edges))
    _ctx.update(ctx)
    _n = len(scope)
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([SEED, 0]).spawn(graphs)]
    with Pool(WORKERS) as pool:
        draws = pool.map(_graph, seeds, chunksize=1)
    out = {"graphs": graphs, "lines": {}}
    for line in odds.LINES:
        v = np.array([d[line] for d in draws])
        r = int((v[np.isfinite(v)] <= observed[line]).sum())
        out["lines"][line] = {
            "observed": observed[line],
            "null_mean": float(np.nanmean(v)),
            "p_below_null": (r + 1) / (int(np.isfinite(v).sum()) + 1),
        }
    out["p_max"] = max(x["p_below_null"] for x in out["lines"].values())
    logger.info("order null: %s", out["lines"])
    return out
