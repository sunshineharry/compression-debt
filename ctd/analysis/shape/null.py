"""Null model of the shape displacement: rewire each development's internal dependencies at random.

Paper: Methods, "Null models" (shape); Results ("the observed shape displacement lies above most of its null
distribution"); Supplementary Section "Null model for shape", Fig. S3a.

Is the displacement of OpenAI's written debt from the human projects' a consequence of the dependencies that point
from one declaration to another, or would it arise whenever each declaration keeps its number of dependencies and its
token count? A *development* is, for an OpenAI main result, the declarations in the modules of its import closure and,
for a human project, the project's own declarations. Inside a development the declarations are condensed (strongly
connected components become one node) and ordered by a Kahn sort: first the module's position in the import order of
the development, then the position in the source, then the name. Each node keeps its number of dependencies ``k`` and
the number ``kp`` of them in proofs: its new dependencies are ``k`` nodes drawn without replacement from the nodes before
it, ``kp`` of them being proof dependencies. |S|w and |P|u stay as measured; |P|w of every main result is recomputed on the
random graph (its own proof tokens plus every node reachable from the new proof dependencies), and the displacement of
debt and of D is recomputed. The empirical one-sided p value is (r + 1) / (n + 1), r counting the graphs whose
displacement reaches the observed one (Eq. eq:p).
"""

from __future__ import annotations

import heapq
import logging
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from ctd import tables
from ctd.analysis import comparison
from ctd.analysis.bootstrap import interval
from ctd.analysis.coordinates import coordinates
from ctd.analysis.shape import displacement
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

SEED = 20261105
GRAPHS = 1000
WORKERS = 7
NO_POSITION = 10**9  # declarations without a recorded position come last in their module

_devs: dict = {}


def _library(work: Workdir, library: str):
    """Declarations (tokens), dependencies written in the source, positions and imports of one library."""
    d = tables.read(tables.DECLARATIONS, work.tables, filters=[("library", "==", library)])
    w = tables.read(
        tables.WRITTEN_NAMES,
        work.tables,
        columns=["library", "caller", "callee", "part", "written"],
        filters=[("library", "==", library)],
    )
    imp = tables.read(tables.MODULE_IMPORTS, work.tables, filters=[("library", "==", library)])
    D = {n: (int(s), int(p)) for n, s, p in zip(d.name, d.s_tok, d.p_tok, strict=True)}
    w = w[w.written & w.caller.notna() & w.callee.isin(D) & (w.caller != w.callee)]
    G = {n: set() for n in D}
    P = {n: set() for n in D}
    for c, e, part in zip(w.caller, w.callee, w.part, strict=True):
        G[c].add(e)
        if part == "P":
            P[c].add(e)
    pos = {n: int(x) for n, x in zip(d.name, d.start_line, strict=True) if pd.notna(x)}
    module_of = dict(zip(d.name, d.module, strict=True))
    imports = imp.groupby("module").imported.apply(list).to_dict()
    return D, G, P, pos, module_of, imports


def reach(n, D, G, P, allowed=None) -> int:
    """|P|w of a result: its own proof tokens plus the tokens of every declaration reachable from its proof."""
    seen: set = set()
    stack = [x for x in P[n] if allowed is None or x in allowed]
    while stack:
        v = stack.pop()
        if v in seen or v == n:
            continue
        seen.add(v)
        stack += [x for x in G[v] - seen if allowed is None or x in allowed]
    return D[n][1] + sum(D[v][0] + D[v][1] for v in seen)


def module_rank(modules, imports) -> dict[str, int]:
    ms = set(modules)
    deps = {m: [x for x in imports.get(m, []) if x in ms] for m in ms}
    indegree = {m: len(deps[m]) for m in ms}
    callers = defaultdict(list)
    for m in ms:
        for x in deps[m]:
            callers[x].append(m)
    heap = [m for m in ms if indegree[m] == 0]
    heapq.heapify(heap)
    out: dict[str, int] = {}
    while heap:
        m = heapq.heappop(heap)
        out[m] = len(out)
        for u in callers[m]:
            indegree[u] -= 1
            if indegree[u] == 0:
                heapq.heappush(heap, u)
    for m in ms:
        out.setdefault(m, len(out))
    return out


def development(nodes, D, G, P, module_of, pos, rank, roots) -> dict:
    nodes = sorted(nodes)
    ix = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)
    edges = [(ix[a], ix[b]) for a in nodes for b in G[a] if b in ix]
    proof = {(ix[a], ix[b]) for a in nodes for b in P[a] if b in ix}
    a_, b_ = np.array([e[0] for e in edges], int), np.array([e[1] for e in edges], int)
    _, lab = connected_components(csr_matrix((np.ones(len(edges)), (a_, b_)), shape=(N, N)), directed=True, connection="strong")
    nc = int(lab.max()) + 1 if N else 0
    w = np.zeros(nc)
    np.add.at(w, lab, [D[n][0] + D[n][1] for n in nodes])
    key = [(rank.get(module_of.get(n), NO_POSITION), pos.get(n, NO_POSITION), n) for n in nodes]
    ckey: dict = {}
    for i, k in enumerate(key):
        c = lab[i]
        ckey[c] = min(ckey.get(c, k), k)
    cond = {(lab[x], lab[y]) for x, y in edges if lab[x] != lab[y]}
    cond_proof = {(lab[x], lab[y]) for x, y in proof if lab[x] != lab[y]}
    out, out_p = defaultdict(set), defaultdict(set)
    indegree = np.zeros(nc, int)
    callers = defaultdict(list)
    for u, v in cond:
        out[u].add(v)
        indegree[u] += 1
        callers[v].append(u)
    for u, v in cond_proof:
        out_p[u].add(v)
    heap = [(ckey[c], c) for c in range(nc) if indegree[c] == 0]
    heapq.heapify(heap)
    rk = np.full(nc, -1)
    t = 0
    while heap:
        _, c = heapq.heappop(heap)
        rk[c] = t
        t += 1
        for u in callers[c]:
            indegree[u] -= 1
            if indegree[u] == 0:
                heapq.heappush(heap, (ckey[u], u))
    if (rk < 0).any():
        raise ValueError("a development is not acyclic after condensation")
    k = np.array([len(out[c]) for c in range(nc)])
    kp = np.array([len(out_p[c]) for c in range(nc)])
    result_info = {
        r: {
            "c": int(lab[ix[r]]),
            "p_tok": D[r][1],
            "self_w": D[r][0] + D[r][1],
            "kp": len({lab[ix[x]] for x in P[r] if x in ix and lab[ix[x]] != lab[ix[r]]}),
        }
        for r in roots
        if r in ix
    }
    return {"nc": nc, "w": w, "rk": rk, "order": np.argsort(rk), "k": k, "kp": kp, "roots": result_info}


def random_lengths(dev: dict, rng: np.random.Generator) -> dict[str, float]:
    nc, rk, order, k, kp, w = dev["nc"], dev["rk"], dev["order"], dev["k"], dev["kp"], dev["w"]
    src, dst, is_proof = [], [], []
    for c in np.nonzero(k > 0)[0]:
        r = rk[c]
        if r < 8 * k[c]:
            t = order[rng.choice(r, size=k[c], replace=False)]
        else:
            t = np.unique(rng.integers(0, r, size=k[c]))
            while len(t) < k[c]:
                t = np.unique(np.r_[t, rng.integers(0, r, size=k[c] - len(t))])
            t = order[t]
        mask = np.zeros(k[c], bool)
        mask[rng.choice(k[c], size=kp[c], replace=False)] = True
        src += [c] * k[c]
        dst += t.tolist()
        is_proof += mask.tolist()
    src, dst, is_proof = np.array(src, int), np.array(dst, int), np.array(is_proof, bool)
    out = {}
    for r, x in dev["roots"].items():
        c = x["c"]
        starts = dst[(src == c) & is_proof][: x["kp"]] if x["kp"] else np.array([], int)
        if len(starts) == 0:
            out[r] = x["p_tok"]
            continue
        rows, cols = np.r_[src, np.full(len(starts), nc)], np.r_[dst, starts]
        g = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nc + 1, nc + 1))
        reached = breadth_first_order(g, nc, directed=True, return_predecessors=False)[1:]
        out[r] = x["p_tok"] + w[reached].sum() - (x["self_w"] if c in reached else 0)
    return out


def _graph(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for key, dev in _devs.items():
        out.update({(key, r): w for r, w in random_lengths(dev, rng).items()})
    return out


def _statistic(frame: pd.DataFrame, lengths: dict) -> tuple[float, float]:
    """Displacement of debt and of D with |P|w replaced by ``lengths`` (keyed by development and result)."""
    t = frame.copy()
    t["W"] = [
        lengths.get((("A|" if s == "A" else "B|") + u, n), w) for s, u, n, w in zip(t["sample"], t.unit, t.name, t.W, strict=True)
    ]
    c = coordinates(t.S_w, t.S_u, t.P_u, t.W, P_w_own=t.P_w_own)
    t = pd.concat([t.drop(columns=["C", "T", "D", "delta", "L", "tau", "delta0"]), c], axis=1)
    d = displacement.displacement(t)
    return d["delta"], d["D"]


def run(work: Workdir, graphs: int = GRAPHS) -> dict:
    openai = comparison.openai_main_results(work)
    human = comparison.human_main_results(work, "primary")
    frame = displacement.assign_strata(comparison.with_coordinates(openai, human))
    units = sorted(openai.name)
    unit_modules = comparison.openai_unit_modules(work, units)
    D, G, P, pos, module_of, imports = _library(work, "openai")
    by_module = defaultdict(set)
    for n, m in module_of.items():
        by_module[m].add(n)
    observed = {}
    _devs.clear()
    for u in units:
        mods = unit_modules[u]
        nodes = set().union(*[by_module[m] for m in mods if m in by_module])
        observed[("A|" + u, u)] = reach(u, D, G, P)
        _devs["A|" + u] = development(nodes, D, G, P, module_of, pos, module_rank(mods, imports), [u])
    for repo, g in human.groupby("unit"):
        d, gg, pp, ps, mo, im = _library(work, repo)
        for n in g.name:
            observed[("B|" + repo, n)] = reach(n, d, gg, pp)
        _devs["B|" + repo] = development(set(d), d, gg, pp, mo, ps, module_rank(sorted(set(mo.values())), im), list(g.name))
    obs = _statistic(frame, observed)
    seeds = np.random.SeedSequence(SEED).spawn(graphs)
    with Pool(WORKERS) as pool:
        random = pool.map(_graph, seeds, chunksize=1)
    values = np.array([_statistic(frame, {**observed, **r}) for r in random])
    out = {"graphs": graphs}
    for j, name in ((0, "delta"), (1, "D")):
        v = values[:, j]
        out[name] = {
            "observed": float(obs[j]),
            "null_mean": float(v.mean()),
            "null_ci": interval(v),
            "p_above_null": (int((v >= obs[j]).sum()) + 1) / (graphs + 1),
        }
    logger.info("shape null: %s", out)
    return out
