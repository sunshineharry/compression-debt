"""Coordinates of compression and the written proof length of a development.

Paper: Methods, Eqs. (written), (coordinates-i) and (debt-level): |P|w(i) = |P_i|_b + sum over j in R(i) of (|S_j|_w +
|P_j|_b); C = ln(|S|u/|S|w), T = ln(max(|P|u, |P|w)/|P|w), D = ln(|P|w/|S|w), delta = D - T, L = (C + T + D)/3, tau = T - C.
Lengths are floored at one token; the maximum keeps T >= 0 when a development's written length exceeds its unfolded proof.
R(i): the declarations of the same body of work (the release, the project or the Mathlib commit) that the proof of i
reaches through the names its author wrote, each counted once.
"""

from collections.abc import Callable, Container, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

COORDINATES = ("C", "T", "D", "delta", "L", "tau")
Predicate = Callable[[str], bool]
Adjacency = tuple[NDArray[np.int64], NDArray[np.int64]]  # CSR: row pointers, column indices


def log_length(x: ArrayLike) -> NDArray[np.float64]:
    """ln of a length in tokens, floored at one token."""
    return np.log(np.maximum(np.asarray(x, dtype=np.float64), 1.0))


def coordinates(S_w: ArrayLike, S_u: ArrayLike, P_u: ArrayLike, P_w: ArrayLike) -> pd.DataFrame:
    s_w, s_u, p_u, p_w = (log_length(x) for x in (S_w, S_u, P_u, P_w))
    C, T, D = s_u - s_w, np.maximum(p_u, p_w) - p_w, p_w - s_w
    index = S_w.index if isinstance(S_w, pd.Series) else None
    return pd.DataFrame({"C": C, "T": T, "D": D, "delta": D - T, "L": (C + T + D) / 3, "tau": T - C}, index=index)


def resolve(name: str, declared: Container[str]) -> str | None:
    """The declaration a written constant belongs to: its nearest declared prefix (``Prod.fst`` is ``Prod``)."""
    while name and name not in declared:
        name = name.rsplit(".", 1)[0] if "." in name else ""
    return name or None


def development_keys(library: str, names: pd.Index, commits: Mapping[str, str]) -> pd.Series:
    """The body of work of each declaration: the release or the project, or for Mathlib its commit in ``commits``."""
    keys = [library] * len(names) if library != "mathlib" else [commits.get(n) for n in names]
    return pd.Series(keys, index=names, dtype=object)


@dataclass(frozen=True)
class Graph:
    """The written names between the declarations of one library that belong to the same development."""

    names: pd.Index
    s_tok: NDArray[np.int64]  # |S_j|_w
    p_tok: NDArray[np.int64]  # |P_j|_b
    is_definition: NDArray[np.bool_]  # unfoldable declaration (non-theorem kernel kind)
    keyed: NDArray[np.bool_]  # the declaration belongs to a development
    proof: Adjacency  # names written in the proof
    statement: Adjacency  # names written in the statement
    either: Adjacency
    def rows(self, names: Iterable[str]) -> NDArray[np.int64]:
        i = self.names.get_indexer(pd.Index(list(names), dtype=object)).astype(np.int64)
        return i[i >= 0]

    def tokens(self, names: Iterable[str]) -> int:  # |S_j|_w + |P_j|_b summed over the named declarations
        i = self.rows(names)
        return int(self.s_tok[i].sum() + self.p_tok[i].sum())


def _adjacency(src: NDArray[np.int64], dst: NDArray[np.int64], n: int) -> Adjacency:
    code = np.unique(src * n + dst)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(code // n, minlength=n), out=indptr[1:])
    return indptr, code % n


def _neighbours(adjacency: Adjacency, rows: NDArray[np.int64]) -> NDArray[np.int64]:
    indptr, indices = adjacency
    lo, size = indptr[rows], indptr[rows + 1] - indptr[rows]
    return indices[np.repeat(lo - np.cumsum(size) + size, size) + np.arange(size.sum())]


def build_graph(declarations: pd.DataFrame, edges: pd.DataFrame, keys: pd.Series, is_definition: NDArray[np.bool_]) -> Graph:
    """Graph of ``edges`` (caller, callee, part) between ``declarations`` (by name) of the same development (``keys``)."""
    names = pd.Index(declarations.index, dtype=object)
    declared = set(names)
    codes, callees = pd.factorize(edges["callee"])
    src = names.get_indexer(edges["caller"]).astype(np.int64)
    dst = names.get_indexer(pd.Index([resolve(c, declared) for c in callees], dtype=object))[codes].astype(np.int64)
    key = pd.factorize(keys.reindex(names))[0]
    ok = (src >= 0) & (dst >= 0) & (src != dst)
    ok[ok] = (key[src[ok]] >= 0) & (key[src[ok]] == key[dst[ok]])
    part = edges["part"].to_numpy(dtype=object)
    masks = (ok & (part == "P"), ok & (part == "S"), ok)
    p_tok, s_tok = declarations["p_tok"].to_numpy(dtype=np.int64), declarations["s_tok"].to_numpy(dtype=np.int64)
    return Graph(names, s_tok, p_tok, is_definition, key >= 0, *(_adjacency(src[m], dst[m], len(names)) for m in masks))


def _reach(
    graph: Graph, starts: NDArray[np.int64], exclude: int, allowed: Predicate | None, *, definitions_only: bool = False
) -> NDArray[np.int64]:
    if starts.size == 0:
        return starts
    seen, found, frontier = np.zeros(len(graph.names), dtype=bool), [], np.unique(starts)
    seen[exclude] = exclude >= 0
    while frontier.size:
        frontier = frontier[~seen[frontier]]
        seen[frontier] = True
        if definitions_only:
            frontier = frontier[graph.is_definition[frontier]]
        if allowed is not None and frontier.size:
            frontier = frontier[np.array([allowed(str(graph.names[i])) for i in frontier], dtype=bool)]
        found.append(frontier)
        frontier = np.unique(_neighbours(graph.either, frontier))
    return np.concatenate(found)


def reach(graph: Graph, starts: Iterable[str], exclude: str | None = None, allowed: Predicate | None = None) -> set[str]:
    """Every declaration reached from ``starts``, never entering ``exclude``, only through ``allowed`` declarations."""
    skip = graph.rows([exclude] if exclude is not None else [])
    return set(graph.names[_reach(graph, graph.rows(starts), int(skip[0]) if len(skip) else -1, allowed)])


def _from(
    graph: Graph, adjacency: Adjacency, name: str, allowed: Predicate | None, *, definitions_only: bool = False
) -> set[str]:
    i = graph.rows([name])
    if not len(i):
        return set()
    return set(graph.names[_reach(graph, _neighbours(adjacency, i), int(i[0]), allowed, definitions_only=definitions_only)])


def supporting(graph: Graph, name: str, allowed: Predicate | None = None) -> set[str]:
    """R(i): the declarations of the development of ``name`` that its proof depends on."""
    return _from(graph, graph.proof, name, allowed)


def statement_definitions(graph: Graph, name: str, allowed: Predicate | None = None) -> set[str]:
    """The definitions of the development that the statement of ``name`` uses, reached through definitions only."""
    return _from(graph, graph.statement, name, allowed, definitions_only=True)


def development_lengths(graph: Graph, names: Iterable[str], allowed: Mapping[str, Predicate] | None = None) -> pd.DataFrame:
    """|P|w and |R(i)| of each result (NaN without a development); ``allowed``: what its proof can reach."""
    names = list(names)
    out, size = np.full((len(names), 2), np.nan), graph.s_tok + graph.p_tok
    for k, (name, i) in enumerate(zip(names, graph.names.get_indexer(pd.Index(names, dtype=object)), strict=True)):
        if i >= 0 and graph.keyed[i]:
            reached = _reach(graph, _neighbours(graph.proof, np.array([i])), int(i), (allowed or {}).get(name))
            out[k] = graph.p_tok[i] + size[reached].sum(), len(reached)
    return pd.DataFrame(out, index=pd.Index(names, dtype=object), columns=["P_w", "n_reached"])


def statement_definition_lengths(
    graph: Graph, names: Iterable[str], allowed: Mapping[str, Predicate] | None = None
) -> pd.DataFrame:
    """Token-conserving ``S_w_def``, ``P_w_def`` and ``n_statement_defs`` partitioning own-development statement definitions."""
    names = list(names)
    out, size = np.full((len(names), 3), np.nan), graph.s_tok + graph.p_tok
    for k, (name, i) in enumerate(zip(names, graph.names.get_indexer(pd.Index(names, dtype=object)), strict=True)):
        if i >= 0 and graph.keyed[i]:
            gate = (allowed or {}).get(name)
            reached = _reach(graph, _neighbours(graph.proof, np.array([i])), int(i), gate)
            defs = _reach(graph, _neighbours(graph.statement, np.array([i])), int(i), gate, definitions_only=True)
            proof_only = np.setdiff1d(reached, defs)
            out[k] = graph.s_tok[i] + size[defs].sum(), graph.p_tok[i] + size[proof_only].sum(), len(defs)
    return pd.DataFrame(out, index=pd.Index(names, dtype=object), columns=["S_w_def", "P_w_def", "n_statement_defs"])
