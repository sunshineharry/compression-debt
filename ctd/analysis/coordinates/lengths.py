"""Written proof length of a whole development, |P|w, and the declarations that make it up.

Paper: Methods, "Written and unfolded lengths", Eq. (written)

    |P|w(i) = |P_i|_b + sum over j in R(i) of (|S_j|_w + |P_j|_b),

where |P|b is the bare proof of a declaration (``declarations.p_tok``) and R(i) is the set of self-written declarations
reachable from the proof of i through written names, each declaration counted once. Which declarations are self-written
depends on the library (``development_keys``). The graph of written names, the reach through it and the lengths are
implemented here once: the supporting declarations of a main theorem (Appendix H) and the definitions that its statement
uses are reached by the same function, ``reach``.

Inputs are the hand-off tables of ``ctd.tables``: ``declarations`` gives |S_j|_w and |P_j|_b (``s_tok``, ``p_tok``, helpers
not merged), and ``written_names`` gives the names each declaration writes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import pandas as pd

from ctd import tables


def resolve(name: str, declared: Mapping[str, object] | set[str]) -> str | None:
    """The declaration a written constant belongs to: its nearest prefix that has a source position.

    The .ilean tables record constructors, projections and generated auxiliary
    constants (``Prod.fst``, ``foo.proof_1``) under their own names; their text
    is part of the declaration that generated them, so ``Prod.fst`` counts as
    ``Prod``. Returns None for a constant of another library.
    """
    x = name
    while x:
        if x in declared:
            return x
        if "." not in x:
            return None
        x = x.rsplit(".", 1)[0]
    return None


def development_keys(declarations: pd.DataFrame, mathlib_commits: Mapping[str, str] | None = None) -> dict[str, str]:
    """Development each declaration belongs to; a declaration is self-written for a result with the same key.

    - OpenAI: the release's own declarations. A proof can only reach declarations
      in its import closure, so keying the whole release as one development gives
      exactly "the release's own declarations in the result's import closure".
    - Human project: the project's own declarations (key = library).
    - Mathlib: the declarations introduced by the same commit (key = that commit).
      A Mathlib declaration without a known introducing commit gets no key and is
      self-written for nothing.

    ``declarations`` is indexed by declaration name; the result maps name to key.
    """
    keys: dict[str, str] = {}
    for name, library in zip(declarations.index, declarations["library"], strict=True):
        if library != "mathlib":
            keys[name] = library
            continue
        if mathlib_commits is None:
            raise ValueError("Mathlib declarations need the introducing commits (mathlib_entries.commit)")
        commit = mathlib_commits.get(name)
        if commit is not None:
            keys[name] = commit
    return keys


@dataclass
class Graph:
    """The written names of one library: edges between declarations of the same development."""

    declarations: pd.DataFrame  # indexed by name: s_tok, p_tok
    keys: Mapping[str, str]  # development of each declaration
    out_all: dict[str, dict[str, None]]  # every declaration a declaration writes, in its statement or proof
    out_proof: dict[str, dict[str, None]]  # those it writes in its proof
    out_statement: dict[str, dict[str, None]]  # those it writes in its statement


def build_graph(declarations: pd.DataFrame, written: pd.DataFrame, keys: Mapping[str, str]) -> Graph:
    """The graph of ``written`` (caller, callee, part) over ``declarations``, keeping the edges inside one development."""
    declared = set(declarations.index)
    resolved = {c: resolve(c, declared) for c in set(written["callee"])}
    out_all: dict[str, dict[str, None]] = {}
    out_proof: dict[str, dict[str, None]] = {}
    out_statement: dict[str, dict[str, None]] = {}
    for caller, callee, part in zip(written["caller"], written["callee"], written["part"], strict=True):
        target = resolved[callee]
        if target is None or target == caller or caller not in keys or keys.get(target) != keys[caller]:
            continue
        out_all.setdefault(caller, {})[target] = None
        (out_proof if part == "P" else out_statement if part == "S" else {}).setdefault(caller, {})[target] = None
    return Graph(declarations, keys, out_all, out_proof, out_statement)


def reach(
    graph: Graph, starts: Iterable[str], exclude: str | None = None, allowed: Callable[[str], bool] | None = None
) -> set[str]:
    """Every declaration reached from ``starts`` through the written names, except ``exclude`` (the declaration itself)."""
    ok = lambda x: x != exclude and (allowed is None or allowed(x))  # noqa: E731
    seen: set[str] = set()
    stack = [x for x in starts if ok(x)]
    while stack:
        j = stack.pop()
        if j in seen:
            continue
        seen.add(j)
        stack.extend(x for x in graph.out_all.get(j, {}) if x not in seen and ok(x))
    return seen


def supporting(graph: Graph, name: str) -> set[str]:
    """R(i): the declarations written for ``name`` that its proof depends on."""
    return reach(graph, graph.out_proof.get(name, {}), exclude=name)


def statement_definitions(graph: Graph, name: str, is_definition: Callable[[str], bool]) -> set[str]:
    """The definitions that the statement of ``name`` uses, through definitions only."""
    return reach(graph, graph.out_statement.get(name, {}), exclude=name, allowed=is_definition)


def development_lengths(results: Iterable[str], graph: Graph) -> pd.DataFrame:
    """|P|w for each result of one library.

    Returns a frame indexed by result name with ``P_w`` (|P|w) and ``n_reached`` (|R(i)|). Both are missing for a result
    that has no source position or no development key.
    """
    size = dict(zip(graph.declarations.index, graph.declarations["s_tok"] + graph.declarations["p_tok"], strict=True))
    proof = dict(zip(graph.declarations.index, graph.declarations["p_tok"], strict=True))
    rows = []
    for i in results:
        if i not in proof or i not in graph.keys:
            rows.append((i, None, None))
            continue
        seen = supporting(graph, i)
        rows.append((i, int(proof[i]) + sum(int(size[j]) for j in seen), len(seen)))
    frame = pd.DataFrame(rows, columns=["name", "P_w", "n_reached"]).set_index("name")
    return frame.astype({"P_w": "Int64", "n_reached": "Int64"})


def library_graph(work, library: str, keys: Mapping[str, str] | None = None) -> Graph:
    """The graph of one library from its declaration and written-name tables.

    Mathlib's dependency edges include the constants of the kernel type of a statement; for the other libraries only
    names written in the source count. Libraries other than Mathlib are one development each; a Mathlib declaration is
    in the development of the commit that introduced it, unless ``keys`` assigns the developments otherwise.
    """
    d = tables.read(tables.DECLARATIONS, work.tables, filters=[("library", "==", library)]).set_index("name")
    w = tables.read(
        tables.WRITTEN_NAMES,
        work.tables,
        columns=["library", "caller", "callee", "part", "written"],
        filters=[("library", "==", library)],
    )
    commits = None
    if library == "mathlib":
        w = w[w.part.notna() & w.callee.isin(set(d.index)) & w.caller.isin(set(d.index))]
        if keys is None:
            e = tables.read(tables.MATHLIB_ENTRIES, work.tables, columns=["name", "commit"])
            commits = dict(zip(e.name, e.commit, strict=True))
    else:
        w = w[w.written & w.caller.notna()]
    if keys is None:
        keys = development_keys(d.assign(library=library), commits)
    return build_graph(d, w, keys)


def of_library(work, library: str, names: Iterable[str], keys: Mapping[str, str] | None = None) -> pd.Series:
    """|P|w of the named results of one library."""
    return development_lengths(names, library_graph(work, library, keys)).P_w


def bare_proofs(work, libraries: Iterable[str]) -> dict[tuple[str, str], int]:
    """|P|b, the written length of the proof of the declaration itself, of every declaration of the libraries."""
    d = tables.read(
        tables.DECLARATIONS, work.tables, columns=["library", "name", "p_tok"], filters=[("library", "in", list(libraries))]
    )
    return {(library, name): int(p) for library, name, p in zip(d.library, d.name, d.p_tok, strict=True)}
