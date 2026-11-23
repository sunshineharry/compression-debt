"""Null models of the overlap between what OpenAI and the human projects call.

Paper: Methods, "Null models"; Supplementary Appendix E, Fig. S4.

Statistic: the share of the theorems that human projects call which OpenAI also calls (as in ``overlap``), computed
on each of the 200 equal-size subsamples of ``equal_size``. Theorems are blocked by their bin of field and entry period.
Two nulls, five random graphs per subsample, 1,000 in all:

- the degree-preserving baseline, a curveball randomization within each block (Strona et al. 2014; Carstens 2015): each
  trade picks two caller modules of the block and redistributes, between them, the theorems that only one of them
  calls; every module keeps its number of theorems and every theorem its total number of callers. The number of trades
  per block is 100 times its number of caller modules, or 200 or 400 times where the share and the Jaccard index of 50
  independent chains at the shorter length differ from those at twice the length by more than 3.384 standard errors
  (Bonferroni over the blocks);
- an Erdos-Renyi graph within each block: each side keeps its number of calls, which fall uniformly on the cells
  (caller module x theorem of the block).
"""

from __future__ import annotations

import logging
import random
from multiprocessing import Pool

import numpy as np

from ctd import fields, statistics
from ctd.analysis.called import overlap
from ctd.analysis.called.inputs import Inputs
from ctd.statistics import child_seeds

logger = logging.getLogger(__name__)

GRAPHS_PER_DRAW = statistics.GRAPHS // statistics.DRAWS  # random graphs for each equal-size subsample
CONVERGENCE_CHAINS = 50
BONFERRONI_Z = 3.3840
TRADE_FACTORS = (100, 200, 400)

_state: dict = {}


def _union_stats(rows, cls) -> tuple[float, float]:
    o = set().union(*[r for r, c in zip(rows, cls, strict=True) if c])
    p = set().union(*[r for r, c in zip(rows, cls, strict=True) if not c])
    i = len(o & p)
    return i / max(len(p), 1), i / max(len(o | p), 1)


def _by_block(rows, cls, block) -> list:
    out = []
    for b in range(_state["n_blocks"]):
        rr, cc = [], []
        for r, c in zip(rows, cls, strict=True):
            x = frozenset(j for j in r if block[j] == b)
            if x:
                rr.append(x)
                cc.append(c)
        out.append((rr, cc))
    return out


def curveball(rows, trades: int, rnd: random.Random, record_every: int | None = None, cls=None):
    n = len(rows)
    rows = [set(r) for r in rows]
    record = [_union_stats(rows, cls)] if record_every else None
    for t in range(1, trades + 1):
        if n >= 2:
            a, b = rnd.sample(range(n), 2)
            ra, rb = rows[a], rows[b]
            only_a, only_b = ra - rb, rb - ra
            if only_a and only_b:
                pool = list(only_a | only_b)
                rnd.shuffle(pool)
                shared = ra & rb
                k = len(only_a)
                rows[a], rows[b] = shared | set(pool[:k]), shared | set(pool[k:])
        if record_every and t % record_every == 0:
            record.append(_union_stats(rows, cls))
    return rows, record


def _chain(seed: int):
    rows, cls, factor = _state["chain"]
    return curveball(rows, 2 * factor * len(rows), random.Random(seed), record_every=factor * len(rows), cls=cls)[1]


def _converged(rows, cls, factor: int) -> bool:
    _state["chain"] = (rows, cls, factor)
    seeds = [int(s.generate_state(1)[0]) for s in child_seeds("null/overlap/convergence", CONVERGENCE_CHAINS)]
    with Pool(statistics.WORKERS) as pool:
        records = pool.map(_chain, seeds)
    a = np.array([r[1] for r in records])
    b = np.array([r[2] for r in records])
    sd = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2)
    se = sd * np.sqrt(2 / CONVERGENCE_CHAINS)
    return bool(((se == 0) | (np.abs(b.mean(0) - a.mean(0)) < BONFERRONI_Z * se)).all())


def _trade_factor(rows, cls) -> int:
    if len(rows) < 2:  # a block with fewer than two callers has nothing to trade
        return TRADE_FACTORS[0]
    for factor in TRADE_FACTORS:
        if _converged(rows, cls, factor):
            return factor
    raise ValueError("the curveball chains of a block do not converge at the longest trade count")


def _graph(task):
    version, draw, seed = task
    rows, cls = _state["draws"][draw]
    block = _state["block"]
    rnd = random.Random(seed)
    nr, nc = [], []
    for b, (rr, cc) in enumerate(_by_block(rows, cls, block)):
        if version == "curveball":
            out, _ = curveball(rr, _state["factors"][b] * len(rr), rnd)
            nr += out
            nc += cc
        else:
            cells = np.nonzero(block == b)[0]
            rng = np.random.default_rng(seed + b)
            for c in (1, 0):
                n_c = sum(1 for x in cc if x == c)
                edges = sum(len(r) for r, x in zip(rr, cc, strict=True) if x == c)
                if edges:
                    pick = rng.choice(n_c * len(cells), size=edges, replace=False)
                    nr.append(set(cells[pick % len(cells)].tolist()))
                    nc.append(c)
    return version, draw, *_union_stats(nr, nc)


def run(inputs: Inputs, subsamples: list[list[int]], graphs: int = statistics.GRAPHS) -> dict:
    """``subsamples``: the equal-size subsamples of ``equal_size``; ``graphs`` random graphs per null model."""
    draws_n = max(1, graphs // GRAPHS_PER_DRAW)  # equal-size subsamples used; each gets GRAPHS_PER_DRAW random graphs
    t = inputs.theorems
    scope, position = overlap.scope_positions(inputs)
    order = {f: i for i, f in enumerate(fields.FIELD_ORDER)}
    keys = list(zip(t.field.map(order).values[scope], t.period.values[scope], strict=True))
    layers = sorted(set(keys))  # blocks are numbered by field in the fixed field order, then by period
    block = np.array([layers.index(x) for x in keys])
    index = {n: i for i, n in enumerate(t.name)}
    pc = inputs.callers.project_calls  # only theorems entered by the project's version date
    pc = pc[pc.name.isin(index)].assign(p=lambda d: position[d.name.map(index).values])
    project_rows = [frozenset(g.p.tolist()) for _, g in pc[pc.p >= 0].groupby(["repo", "module"])]
    modules = {m: np.unique(position[v][position[v] >= 0]) for m, v in inputs.module_theorems.items()}
    draws = []
    for drawn in subsamples[:draws_n]:
        rows = [frozenset(modules[m].tolist()) for m in overlap.files_of(inputs, drawn) if len(modules[m])]
        draws.append((rows + project_rows, [1] * len(rows) + [0] * len(project_rows)))
    observed = np.array([_union_stats(r, c) for r, c in draws])
    _state.update(draws=draws, block=block, n_blocks=len(layers))
    first_rows, first_cls = draws[0]
    _state["factors"] = [_trade_factor(rr, cc) for rr, cc in _by_block(first_rows, first_cls, block)]
    logger.info("trade factors by block: %s", dict(zip(*np.unique(_state["factors"], return_counts=True), strict=True)))

    seeds = {
        v: [int(s.generate_state(1)[0]) for s in child_seeds(f"null/overlap/{v}", draws_n * GRAPHS_PER_DRAW)]
        for v in ("curveball", "erdos_renyi")
    }
    tasks = [
        (v, g // GRAPHS_PER_DRAW, seeds[v][g]) for v in ("curveball", "erdos_renyi") for g in range(draws_n * GRAPHS_PER_DRAW)
    ]
    with Pool(statistics.WORKERS) as pool:
        results = pool.map(_graph, tasks, chunksize=2)
    out = {"observed": {"value": float(observed[:, 0].mean()), "range": statistics.interval(observed[:, 0])}}
    for v in ("curveball", "erdos_renyi"):
        share = np.array([x[2] for x in results if x[0] == v])
        out[v] = {"value": float(share.mean()), "range": statistics.interval(share)}
    return out
