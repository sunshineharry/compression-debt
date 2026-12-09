"""Null models (Methods, "Null models"; Supplementary Appendices C and E, Fig. 2(b), Fig. S4).

Calls are rewired within field groups to theorems the caller could have called, earlier in the order of Mathlib's condensed
dependency graph (Tarjan 1972; Kahn 1962) for Mathlib authors, keeping each caller's number of calls; p = (r + 1)/(n + 1).
The overlap is recomputed on curveball (Strona et al. 2014) and Erdos-Renyi graphs within bins of field and entry period;
the curveball length is the shortest whose chains agree with twice its length within Bonferroni-corrected Monte Carlo error.
"""

import heapq
import logging
import random
from collections.abc import Sequence
from multiprocessing import Pool
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm

from ctd import statistics, tables
from ctd.analysis.called import association, comparison
from ctd.analysis.data import AnalysisData

logger = logging.getLogger(__name__)

CONVERGENCE_CHAINS, TRADE_FACTORS, FAMILY_ERROR = 50, (100, 200, 400), 0.05  # curveball convergence: chains, lengths, error
VERSIONS = ("curveball", "erdos_renyi")
Rows = Sequence[frozenset[int] | set[int]]
Block = tuple[list[frozenset[int]], list[int]]  # the rows of one bin and their class (1: the release, 0: projects)
_worker: dict[str, Any] = {}


def _start(state: dict[str, Any]) -> None:
    _worker.update(state)


def _seeds(name: str, n: int) -> list[int]:
    return [int(s.generate_state(1)[0]) for s in statistics.child_seeds(name, n)]


def _condensed(data: AnalysisData) -> tuple[NDArray[np.int32], NDArray[np.int64], NDArray[np.int64]]:
    a, b = data.kernel_edges[:, 0], data.kernel_edges[:, 1]
    a, b, n = a[a != b], b[a != b], len(data.kernel_names)
    return connected_components(csr_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), connection="strong")[1], a, b


def components(data: AnalysisData) -> dict[str, Any]:
    """Strongly connected components with more than one node: their number, nodes and share of all nodes."""
    size = np.bincount(_condensed(data)[0])
    big = size[size > 1]
    return {"components": len(big), "in_components": int(big.sum()), "share": float(big.sum() / len(data.kernel_names))}


def rank(data: AnalysisData, entry_time: dict[str, float]) -> dict[str, int]:
    """Position of each node: callees first, then by the component's earliest entry (unknown: earliest), then name."""
    label, a, b = _condensed(data)
    names, nc = data.kernel_names.to_numpy(dtype=str), int(label.max()) + 1
    earliest = np.full(nc, np.inf)
    np.minimum.at(earliest, label, np.array([entry_time.get(x, -np.inf) for x in names], dtype=float))
    order = np.lexsort((names, label))
    first_name = names[order[np.r_[True, np.diff(label[order]) != 0]]]  # the smallest name of each component
    cond = np.unique(np.stack([label[a], label[b]], 1), axis=0)
    cond = cond[cond[:, 0] != cond[:, 1]]
    indegree = np.bincount(cond[:, 0], minlength=nc)
    callers: dict[int, list[int]] = {}
    for u, v in cond.tolist():
        callers.setdefault(v, []).append(u)
    heap = [(earliest[c], first_name[c], int(c)) for c in np.nonzero(indegree == 0)[0]]
    heapq.heapify(heap)
    position = np.full(nc, -1)
    for t in range(nc):
        if not heap:
            raise ValueError("the condensed graph is not acyclic")
        position[c := heapq.heappop(heap)[2]] = t
        for u in callers.get(c, ()):
            indegree[u] -= 1
            if indegree[u] == 0:
                heapq.heappush(heap, (earliest[u], first_name[u], int(u)))
    return dict(zip(names, position[label].tolist(), strict=True))


def _plans(data: AnalysisData, scope: pd.DataFrame, group: str = "field") -> dict[str, list[Any]]:
    """For each line, caller and ``group`` (field or directory): calls to rewire, candidate targets, and surplus calls."""
    index, c = pd.Index(scope["name"]), data.callers
    edges = {"other": (c.other.drop_duplicates(["caller", "callee"]), ["caller"], "callee")}  # callers: a declaration,
    edges |= {"openai": (c.openai, ["module"], "callee"), "projects": (c.projects, ["repo", "module"], "name")}  # files
    e = tables.rows(data.entries, data.entries["declared"])
    position = rank(data, dict(zip(e["name"], e["time"].astype("int64") / 1000, strict=True)))
    authors = dict(zip(data.entries["name"], data.entries["author_ids"].map(frozenset), strict=True))
    bucket = pd.factorize(scope[group], sort=True)[0]
    by_bucket = {g: np.nonzero(bucket == g)[0] for g in np.unique(bucket)}
    scope_rank = np.array([position.get(n, -1) for n in scope["name"]])
    scope_authors = [authors.get(n, frozenset()) for n in scope["name"]]
    known = np.array([bool(x) for x in scope_authors])
    holders: dict[int, list[int]] = {}
    for i, x in enumerate(scope_authors):
        for author in x:
            holders.setdefault(author, []).append(i)
    version_ok = {r: scope["entry_day"].to_numpy() <= v for r, v in data.versions.items()}
    plans: dict[str, list[Any]] = {}
    for line, (frame, keys, column) in edges.items():
        f = tables.rows(frame, frame[column].isin(scope["name"]))
        first, called, plans[line] = f[keys[0]].to_numpy(), index.get_indexer(f[column]), []
        for rows in f.groupby(keys).indices.values():
            caller, targets = str(first[rows[0]]), np.unique(called[rows])  # caller: the declaration or the repo
            shared = {j for x in authors.get(caller, ()) for j in holders.get(x, [])} if line == "other" else set()
            for g in np.unique(bucket[targets]):
                same, cand = targets[bucket[targets] == g], by_bucket[g]
                if line == "other":
                    cand = cand[known[cand] & (scope_rank[cand] < position.get(caller, -1))]
                    cand = cand[[j not in shared for j in cand]] if shared else cand
                elif line == "projects":
                    cand = cand[version_ok[caller][cand]]
                plans[line].append((same, cand, max(0, len(same) - len(cand))))
    return plans

def _call_graph(seed: int) -> dict[str, dict[str, float]]:
    generator, d = np.random.default_rng(seed), _worker["design"]
    out = {}
    for line, plan in _worker["plans"].items():
        y = np.zeros(len(d.layer))
        for targets, cand, short in plan:
            k = len(targets) - short
            y[targets[k:]] = 1  # surplus calls keep their targets
            y[generator.choice(cand, size=k, replace=False) if len(cand) else targets] = 1
        out[line] = {m: association.debt_slope(d, y, adjusted=m == "adjusted") for m in ("adjusted", "unadjusted")}
    return out


def _run_calls(
    d: association.Design, plans: dict[str, list[Any]], sd: float, stream: str, graphs: int
) -> dict[str, Any]:
    for line, y in d.y.items():  # the calls must give back the observed called theorems
        if set(np.nonzero(y)[0].tolist()) != {int(j) for targets, _, _ in plans[line] for j in targets}:
            raise ValueError(f"the {line} calls do not reproduce the called theorems")
    with Pool(statistics.WORKERS, initializer=_start, initargs=({"design": d, "plans": plans},)) as pool:
        draws = pool.map(_call_graph, _seeds(stream, graphs), chunksize=1)
    out: dict[str, Any] = {"graphs": graphs, "adjusted": {}, "unadjusted": {}}
    for model, (line, y) in [(m, x) for m in ("adjusted", "unadjusted") for x in d.y.items()]:
        observed, null = association.debt_slope(d, y, adjusted=model == "adjusted"), np.array([x[line][model] for x in draws])
        row: dict[str, Any] = {"p_below_null": statistics.empirical_p_value(observed, null)}
        out[model][line] = row
        if model == "adjusted":  # odds ratios per doubling of the written proof length (Fig. 2(b))
            odds = [association.per_doubling(x, sd) for x in null[np.isfinite(null)]]
            row |= {"observed": association.per_doubling(observed, sd), "null_mean": float(np.mean(odds))}
            row["null_range"] = statistics.interval(odds)
    return out


def calls(data: AnalysisData, graphs: int) -> dict[str, Any]:
    """Observed slopes of debt against the slopes on ``graphs`` random acyclic graphs (Appendix C)."""
    scope, d, z = association.baseline(data)
    sd = z["delta"][1]
    base = _run_calls(d, _plans(data, scope, "field"), sd, "null/calls", graphs)
    d_dir = association.design(scope.assign(layer=scope["directory"] + "|" + scope["period"]), "P_w", z)
    within_dir = _run_calls(d_dir, _plans(data, scope, "directory"), sd, "null/calls_directory", graphs)
    return base | {"within_directory": within_dir}

def _union_stats(rows: Rows, cls: Sequence[int]) -> tuple[float, float]:
    """The share of the theorems the projects (class 0) call that the release (class 1) also calls; the Jaccard index."""
    o = set().union(*[r for r, c in zip(rows, cls, strict=True) if c])
    p = set().union(*[r for r, c in zip(rows, cls, strict=True) if not c])
    return len(o & p) / max(len(p), 1), len(o & p) / max(len(o | p), 1)


def _by_block(rows: list[frozenset[int]], cls: list[int], block: NDArray[np.intp], n_blocks: int) -> list[Block]:
    out: list[Block] = [([], []) for _ in range(n_blocks)]
    for r, c in zip(rows, cls, strict=True):
        parts: dict[int, set[int]] = {}
        for j in r:
            parts.setdefault(int(block[j]), set()).add(j)
        for b, x in parts.items():
            out[b][0].append(frozenset(x))
            out[b][1].append(c)
    return out


def curveball(rows: Rows, trades: int, rnd: random.Random) -> list[set[int]]:
    """Trades between two random rows of the theorems only one of them calls; row and column totals are kept."""
    out = [set(r) for r in rows]
    for _ in range(trades if len(out) >= 2 else 0):
        a, b = rnd.sample(range(len(out)), 2)
        only_a, only_b = out[a] - out[b], out[b] - out[a]
        if only_a and only_b:
            pool = sorted(only_a | only_b)
            rnd.shuffle(pool)
            out[a], out[b] = (out[a] & out[b]) | set(pool[: len(only_a)]), (out[a] & out[b]) | set(pool[len(only_a) :])
    return out


def curveball_chain(rows: Rows, cls: list[int], factor: int, rnd: random.Random) -> tuple[tuple[float, float], ...]:
    """The overlap and Jaccard index after ``factor`` and after twice ``factor`` trades per row."""
    first = curveball(rows, factor * len(rows), rnd)
    return _union_stats(first, cls), _union_stats(curveball(first, factor * len(rows), rnd), cls)


def _chain(task: tuple[int, int, int]) -> tuple[int, tuple[tuple[float, float], ...]]:
    b, factor, seed = task
    rows, cls = _worker["blocks"][b]
    return b, curveball_chain(rows, cls, factor, random.Random(seed))


def _trade_factors(blocks: list[Block]) -> list[int]:
    """Trades per row of each bin: the shortest of TRADE_FACTORS at which the chains have converged."""
    pending = [b for b, (rows, _) in enumerate(blocks) if len(rows) >= 2]  # fewer than two rows: nothing to trade
    z = float(norm.ppf(1 - FAMILY_ERROR / (2 * 2 * len(pending)))) if pending else 0.0  # two statistics per bin
    factors, seeds = [TRADE_FACTORS[0]] * len(blocks), _seeds("null/overlap/convergence", CONVERGENCE_CHAINS)
    with Pool(statistics.WORKERS, initializer=_start, initargs=({"blocks": blocks},)) as pool:
        for factor in TRADE_FACTORS:
            records = pool.map(_chain, [(b, factor, s) for b in pending for s in seeds])
            for b in list(pending):
                a, two = (np.array([r[k] for blk, r in records if blk == b]) for k in (0, 1))  # (chains, 2) at 1x and 2x
                se = np.sqrt((a.var(0, ddof=1) + two.var(0, ddof=1)) / 2) * np.sqrt(2 / CONVERGENCE_CHAINS)
                if ((se == 0) | (np.abs(two.mean(0) - a.mean(0)) < z * se)).all():
                    factors[b] = factor
                    pending.remove(b)
    if pending:
        raise ValueError(f"the curveball chains of bins {pending} do not converge at {TRADE_FACTORS[-1]} trades per row")
    return factors


def _overlap_graph(task: tuple[str, int, int]) -> tuple[str, float]:
    version, draw, seed = task
    rnd, rows, cls = random.Random(seed), [], []
    for b, (rr, cc) in enumerate(_worker["draws"][draw]):
        if version == "curveball":
            rows, cls = rows + curveball(rr, _worker["factors"][b] * len(rr), rnd), cls + cc
            continue
        cells, generator = _worker["cells"][b], np.random.default_rng([seed, b])
        for c in (1, 0):  # each side's calls fall uniformly on its (file, theorem) cells of the bin
            if calls := sum(len(r) for r, x in zip(rr, cc, strict=True) if x == c):
                pick = generator.choice(cc.count(c) * len(cells), size=calls, replace=False)
                rows, cls = [*rows, set(cells[pick % len(cells)].tolist())], [*cls, c]
    return version, _union_stats(rows, cls)[0]


def overlap(data: AnalysisData, subsamples: list[list[int]], graphs: int) -> dict[str, Any]:
    """The overlap of Appendix E under the curveball and Erdos-Renyi null models (``graphs`` random graphs each)."""
    chosen = [g % len(subsamples) for g in range(graphs)]
    used = subsamples[: min(graphs, len(subsamples))]
    block, layers = pd.factorize(data.theorems["layer"], sort=True)
    index, pc, units = pd.Index(data.theorems["name"]), data.callers.projects, sorted(data.openai["unit"])
    projects = [frozenset(index.get_indexer(g).tolist()) for _, g in pc.groupby(["repo", "module"])["name"]]
    draws = []
    for drawn in used:
        rows = [frozenset(data.module_theorems[m].tolist()) for m in comparison.files_of(data, units, drawn)]
        draws.append(_by_block(rows + projects, [1] * len(rows) + [0] * len(projects), block, len(layers)))
    factors = _trade_factors(draws[0])
    logger.info("trade factors by bin: %s", dict(zip(*np.unique(factors, return_counts=True), strict=True)))
    seeds = {v: _seeds(f"null/overlap/{v}", graphs) for v in VERSIONS}
    tasks = [(v, chosen[g], seeds[v][g]) for v in VERSIONS for g in range(graphs)]
    state = {"draws": draws, "factors": factors, "cells": [np.nonzero(block == b)[0] for b in range(len(layers))]}
    with Pool(statistics.WORKERS, initializer=_start, initargs=(state,)) as pool:
        results = pool.map(_overlap_graph, tasks, chunksize=2)
    shares = {v: [x for k, x in results if k == v] for v in VERSIONS}
    return {"graphs": len(tasks) // 2} | {
        v: {"value": float(np.mean(x)), "range": statistics.interval(x)} for v, x in shares.items()
    }


def run(data: AnalysisData, subsamples: list[list[int]], graphs: int) -> dict[str, Any]:
    """The components of Mathlib's dependency graph; with ``graphs`` > 0, both null models."""
    out: dict[str, Any] = {"components": components(data)}
    return out | ({"calls": calls(data, graphs), "overlap": overlap(data, subsamples, graphs)} if graphs > 0 else {})
