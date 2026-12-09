"""Lengths of the results of a Lean library, and the declaration-level tables behind them.

Paper: Methods, "Written and unfolded lengths" and "Data". A *result* is a declaration with its helpers (theorems of its module
only it uses, in its proof). The statement cone follows definitions only. A declaration without written names (``to_additive``
copies) falls back to its kernel references. ``sorry``: ``sorryAx`` in the kernel closure, as ``#print axioms`` reports it."""

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ctd import tables
from ctd.measure.lean.ilean import Declaration, locate, parse_module
from ctd.measure.lean.unfold import Ints, cone_sums, csr

logger = logging.getLogger(__name__)

Constants = dict[str, dict[str, Any]]
Declarations = dict[str, Declaration]
Tables = dict[str, pd.DataFrame]


@dataclass
class Library:
    """What to measure: where the sources are, which modules hold results, which names are main results."""

    name: str  # value of the ``library`` column
    roots: list[tuple[Path, Path]]  # (.ilean directory, source directory); the first that has a module wins
    targets: tuple[str, ...]  # module-name prefixes that hold results; a trailing ``$`` matches the module exactly
    declared: tuple[str, ...]  # module-name prefixes whose declarations are written to the tables
    keep: frozenset[str] = frozenset()  # declarations never merged into another one as helpers
    main: frozenset[str] = frozenset()  # main results


def read_declarations(constants: Constants, roots: list[tuple[Path, Path]]) -> tuple[Declarations, dict[str, list[str]]]:
    """Declarations with a source position and module imports; a name declared again keeps earlier calls as ``copies``."""
    declarations: Declarations = {}
    imports: dict[str, list[str]] = {}
    versions: Counter[Any] = Counter()
    for m in sorted({j["m"] for j in constants.values() if j["m"]}):
        ilean, source = locate(roots, m)
        if ilean is not None:
            found, imports[m], version = parse_module(ilean, source)
            versions[version] += 1
            for name, x in found.items():
                x.module = m
                if (earlier := declarations.get(name)) is not None and earlier.module != m:
                    x.copies = [*earlier.copies, (earlier.module, earlier.sref, earlier.pref)]
                declarations[name] = x
    logger.info("%d declarations in %d modules with .ilean (versions %s)", len(declarations), len(imports), dict(versions))
    return declarations, imports


def measure_export(dump: Path, lib: Library) -> Tables:
    """``measure`` on the constants of an export (the first line of a name wins)."""
    constants: Constants = {}
    with dump.open() as f:
        for j in map(json.loads, f):
            constants.setdefault(j["n"], j)
    return measure(constants, *read_declarations(constants, lib.roots), lib)


def uses_sorry(constants: Constants) -> set[str]:
    """Constants whose type or value reaches ``sorryAx`` through kernel references (``sorryAx`` included)."""
    tainted, new = {"sorryAx"}, {"sorryAx"}
    while new:
        new = {n for n, c in constants.items() if n not in tainted and not tainted.isdisjoint(c["tc"] + c["vc"])}
        tainted |= new
    return tainted


def matcher(patterns: Iterable[str]) -> Callable[[str], bool]:
    """Module-name test: a pattern is a prefix, or an exact module name when it ends with ``$``."""
    exact = {p[:-1] for p in patterns if p.endswith("$")}
    prefix = tuple(p for p in patterns if not p.endswith("$")) or ("\0",)
    return lambda m: m in exact or m.startswith(prefix)


def _calls(constants: Constants, declarations: Declarations, names: list[str]) -> tuple[Any, ...]:
    """Per declaration, as indices into ``names``: statement and proof calls, those written as the callee's own name and those
    written at all, and kernel fallback. A statement also calls its kernel type's constants (``↔`` leaves no .ilean entry)."""
    idx = {n: i for i, n in enumerate(names)}
    resolved: dict[str, int | None] = {}

    def rep(t: str) -> int | None:
        """The declaration a constant belongs to: its nearest prefix with a source position."""
        if t not in resolved:
            x = t
            while x not in idx and "." in x:
                x = x.rsplit(".", 1)[0]
            resolved[t] = idx.get(x)
        return resolved[t]

    def resolve(refs: Iterable[str], i: int) -> set[int]:
        return {r for t in set(refs) if (r := rep(t)) is not None and r != i}

    S, P, exact, written, fallback = [], [], [], [], np.zeros(len(names), bool)
    for i, n in enumerate(names):
        x, k = declarations[n], constants.get(n, {})
        fallback[i] = not x.sref and not x.pref and bool(k.get("tc") or k.get("vc"))
        written.append((resolve(x.sref, i), resolve(x.pref, i)))  # nothing written when falling back
        S.append(written[-1][0] | resolve(k.get("tc", ()), i))
        P.append(resolve(k["vc"], i) if fallback[i] else written[-1][1])
        exact.append(tuple({idx[t] for t in refs if t in idx and t != n} for refs in (x.sref, x.pref)))
    return S, P, exact, written, fallback


def _owners(S: list[set[int]], P: list[set[int]], names: list[str], kind: Any, mod: Any, keep: frozenset[str]) -> Ints:
    """The result of each declaration: a theorem whose only caller, of its module, uses it in its proof is a helper of it."""
    callers: list[set[int]] = [set() for _ in names]
    for i in range(len(names)):
        for j in S[i] | P[i]:
            callers[j].add(i)
    owner = np.arange(len(names))
    for i, c in enumerate(callers):
        o = min(c, default=i)
        if len(c) == 1 and kind[i] == tables.THEOREM_KIND and names[i] not in keep and mod[o] == mod[i] and i in P[o]:
            owner[i] = o
    for _ in range(20):
        if (owner[owner] == owner).all():
            break
        owner = owner[owner]
    cyc = owner[owner] != owner
    owner[cyc] = np.flatnonzero(cyc)
    return owner


def measure(constants: Constants, declarations: Declarations, imports: dict[str, list[str]], lib: Library) -> Tables:
    """The ``results`` (field left empty), ``declarations``, ``written_names`` and ``module_imports`` rows of one library."""
    names = sorted(declarations)
    S, P, exact, written, fallback = _calls(constants, declarations, names)
    n = len(names)
    kind = np.array([constants.get(name, {}).get("k", "def") for name in names])
    deflike = np.isin(kind, tables.DEFINITION_KINDS)
    stok = np.array([declarations[name].s_tok for name in names], np.int64)
    ptok = np.array([declarations[name].p_tok for name in names], np.int64)
    mod = np.array([declarations[name].module for name in names])
    owner = _owners(S, P, names, kind, mod, lib.keep)
    ptok_r, P_r, helpers = ptok.copy(), [set(p) for p in P], np.zeros(n, np.int64)
    for i in np.flatnonzero(owner != np.arange(n)):
        ptok_r[owner[i]] += stok[i] + ptok[i]
        P_r[owner[i]] |= S[i] | P[i]
        helpers[owner[i]] += 1

    in_target = matcher(lib.targets)
    roots = [i for i in range(n) if owner[i] == i and in_target(mod[i]) and not constants.get(names[i], {}).get("aux")]
    definition_edges = [(i, j) for i in range(n) if deflike[i] for j in S[i] | P[i] if deflike[j]]
    all_edges = [(i, j) for i in range(n) for j in S[i] | P[i]]
    logger.info("%d results, %d definition edges, %d edges", len(roots), len(definition_edges), len(all_edges))
    definitions, everything, w = csr(n, definition_edges), csr(n, all_edges), stok + ptok
    proof = {r: {j for j in P_r[r] if owner[j] != r} for r in roots}  # the proof cone starts past the helpers

    def cone(edges: tuple[Ints, Ints], seeds: Callable[[int], set[int]]) -> Ints:
        sptr, sdst = csr(len(roots), [(k, j) for k, r in enumerate(roots) for j in seeds(r)])
        return cone_sums(*edges, w, sptr, sdst, np.array(roots, np.int64), np.zeros(n, np.int64))

    sorry = uses_sorry(constants)
    results = pd.DataFrame(
        {
            "library": lib.name,
            "name": [names[r] for r in roots],
            "module": mod[roots],
            "kind": kind[roots],
            "field": None,
            "S_w": stok[roots],
            "P_w_own": ptok_r[roots],
            "S_u": stok[roots] + cone(definitions, lambda r: {j for j in S[r] if deflike[j]}),
            "P_u": ptok_r[roots] + cone(everything, lambda r: proof[r]),
            "P_marg": ptok_r[roots] + cone(everything, lambda r: S[r] | proof[r]) - cone(everything, lambda r: S[r]),
            "sorry": [names[r] in sorry for r in roots],
            "n_helpers": helpers[roots],
            "kernel_fallback": fallback[roots],
            "main": [names[r] in lib.main for r in roots],
        }
    )
    is_declared = matcher(lib.declared)
    declared = [i for i in range(n) if is_declared(mod[i])]
    lines = pd.array([declarations[names[i]].line for i in declared], dtype="Int64")
    table = pd.DataFrame(
        {"library": lib.name, "name": [names[i] for i in declared], "module": mod[declared], "kind": kind[declared]}
    )
    table = table.assign(s_tok=stok[declared], p_tok=ptok[declared], start_line=lines)
    idx = {name: i for i, name in enumerate(names)}
    rows: list[tuple[Any, ...]] = []
    for i in declared:
        name, x = names[i], declarations[names[i]]
        for k, (part, callees) in enumerate((("S", S[i]), ("P", P[i]))):
            rows += [(name, names[j], part, mod[i], j in exact[i][k], j in written[i][k]) for j in sorted(callees)]
        for module, *by_copy in x.copies:  # the calls of the same name declared in another module
            for part, refs in zip("SP", by_copy, strict=True):
                rows += [(name, c, part, module, True, False) for c in sorted(set(refs) & idx.keys() - {name})]
        own = [part for part, refs in (("S", x.sref), ("P", x.pref)) if name in refs]  # writes its own name: calls itself
        rows += [(name, name, part, mod[i], True, False) for part in own]
    columns = ["library", "caller", "callee", "part", "module", "exact", "written"]
    written_names = pd.DataFrame([(lib.name, *row) for row in rows], columns=columns)
    imported = [(lib.name, m, i) for m in sorted({mod[i] for i in declared}) for i in imports.get(m, [])]
    module_imports = pd.DataFrame(imported, columns=["library", "module", "imported"])
    return {"results": results, "declarations": table, "written_names": written_names, "module_imports": module_imports}
