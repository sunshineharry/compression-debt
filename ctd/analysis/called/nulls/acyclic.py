"""The Mathlib dependency graph as a directed acyclic graph with a fixed order of nodes.

Paper: Methods, "Null models": the library is condensed (non-trivial strongly connected components become single
nodes, self-loops dropped) and its nodes are ordered by a topological sort that gives priority to entry date
(Tarjan 1972; Kahn 1962). A theorem may therefore be rewired only to a declaration that comes earlier in this order.
"""

from __future__ import annotations

import heapq

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ctd import tables
from ctd.workdir import Workdir


def _edges(work: Workdir) -> pd.DataFrame:
    w = tables.read(
        tables.WRITTEN_NAMES,
        work.tables,
        columns=["library", "caller", "callee", "part"],
        filters=[("library", "==", "mathlib")],
    )
    return w[w.part.notna()][["caller", "callee"]]  # the kernel graph: written names and constants of statements


def components(work: Workdir) -> dict:
    """Strongly connected components with more than one node: their number, nodes and share of the nodes."""
    e = _edges(work)
    names = pd.Index(pd.unique(np.concatenate([e.caller.values, e.callee.values])))
    a, b = names.get_indexer(e.caller), names.get_indexer(e.callee)
    keep = a != b
    graph = csr_matrix((np.ones(keep.sum(), np.int8), (a[keep], b[keep])), shape=(len(names), len(names)))
    _, label = connected_components(graph, directed=True, connection="strong")
    size = np.bincount(label)
    big = size > 1
    return {
        "nodes": len(names),
        "components": int(big.sum()),
        "in_components": int(size[big].sum()),
        "share_percent": float(100 * size[big].sum() / len(names)),
    }


def rank(work: Workdir, entry_time: dict[str, float]) -> dict[str, int]:
    """Position of every named declaration in the order: a callee always precedes its callers.

    Among the components whose callees are all placed, the one with the earliest entry time comes first (a component
    enters when its earliest member does; a declaration with unknown entry time counts as the earliest), then the
    smallest name.
    """
    e = _edges(work)
    e = e[e.caller != e.callee]
    names = pd.Index(pd.unique(np.concatenate([e.caller.values, e.callee.values])))
    a, b = names.get_indexer(e.caller), names.get_indexer(e.callee)
    n = len(names)
    _, label = connected_components(
        csr_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=True, connection="strong"
    )
    ts = np.array([entry_time.get(x, np.nan) for x in names], float)
    ts = np.where(np.isnan(ts), -np.inf, ts)
    nc = int(label.max()) + 1
    earliest = np.full(nc, np.inf)
    np.minimum.at(earliest, label, ts)
    first_name = pd.Series(names).groupby(label).min().reindex(range(nc)).values
    ca, cb = label[a], label[b]
    k = ca != cb
    cond = pd.DataFrame({"u": ca[k], "v": cb[k]}).drop_duplicates()
    indegree = np.bincount(cond.u.values, minlength=nc)
    callers = cond.groupby("v").u.apply(np.array).to_dict()
    heap = [(earliest[c], first_name[c], c) for c in np.nonzero(indegree == 0)[0]]
    heapq.heapify(heap)
    position = np.full(nc, -1)
    t = 0
    while heap:
        _, _, c = heapq.heappop(heap)
        position[c] = t
        t += 1
        for u in callers.get(c, ()):
            indegree[u] -= 1
            if indegree[u] == 0:
                heapq.heappush(heap, (earliest[u], first_name[u], u))
    if (position < 0).any() or not (position[cond.u.values] > position[cond.v.values]).all():
        raise ValueError("the condensed graph is not acyclic")
    return dict(zip(names, position[label], strict=True))
