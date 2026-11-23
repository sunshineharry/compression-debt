"""Lengths of the results of a Lean library, and the declaration-level tables behind them.

Paper: Methods, "Written and unfolded lengths" (the four lengths of a result, Eq. (written)'s ingredients) and "Data".

Input: the export of every constant of the compiled environment (kernel kind, constants of statement type and
value, see ShapeExport.lean) and the sources with their .ilean tables. A *result* is a declaration together with the
helper declarations written only for it (a theorem called by exactly one declaration of its own module). Its written
statement and proof lengths count tokens; its unfolded lengths add the tokens of every declaration in the dependency
cone: the statement cone follows definitions only, the proof cone follows every written name. Constants that
the elaborator introduced (``to_additive`` copies and the like have no written names) fall back to the kernel
references of their term. The marginal unfolded proof length is the proof cone minus the statement cone.

The tables written are ``results`` (without |P|w, which analysis computes), ``declarations`` (every declaration's own
token counts) and ``written_names`` (the constants each declaration refers to, by part; ``written`` tells names in the
source from constants that occur only in the kernel type of a statement).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ctd.measure.lean.ilean import Locator, direct_imports, parse_module
from ctd.measure.lean.unfold import cone_sums, csr

logger = logging.getLogger(__name__)

DEFLIKE = {"def", "opaque", "induct", "ctor", "quot", "axiom", "rec"}


@dataclass
class Library:
    """What to measure: where the sources are, which modules hold results, which names are main results."""

    name: str  # value of the ``library`` column
    roots: list[tuple[Path, Path]]  # (directory of .ilean files, source directory), first match wins
    targets: tuple[str, ...]  # module-name prefixes that hold results; a trailing ``$`` matches the module exactly
    declared: tuple[str, ...]  # module-name prefixes whose declarations are written to the tables
    keep: frozenset[str] = frozenset()  # declarations that always stay results of their own (never merged as helpers)
    main: frozenset[str] = frozenset()  # main results
    field_of: Callable[[str], str | None] = lambda module: None  # noqa: E731


def read_export(path: Path) -> dict[str, dict]:
    """Constants of the export; the first occurrence of a name wins (batches are merged with the official build first)."""
    constants: dict[str, dict] = {}
    with open(path) as f:
        for line in f:
            j = json.loads(line)
            constants.setdefault(j["n"], j)
    return constants


def read_declarations(
    constants: dict[str, dict], roots, dependencies: dict[str, dict] | None = None
) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Declarations with a source position, read module by module.

    ``dependencies`` are declarations of libraries whose compiled files are not at hand (token counts and the declarations
    they write, already resolved); modules found under ``roots`` take precedence.
    """
    modules = sorted({j["m"] for j in constants.values() if j["m"]})
    locate = Locator([f"{lib}:{src}" for lib, src in roots])
    declarations: dict[str, dict] = {k: dict(v) for k, v in (dependencies or {}).items()}
    imports: dict[str, list[str]] = {}
    missing = 0
    versions: Counter = Counter()
    for i, m in enumerate(modules):
        il, sp = locate.find(m)
        if not il:
            missing += 1
            continue
        found, version = parse_module(il, sp)
        imports[m] = direct_imports(il)
        versions[version] += 1
        for name, x in found.items():
            x["m"] = m
            earlier = declarations.get(name)
            if earlier is not None and earlier["m"] != m and "s_tok" in earlier and name not in (dependencies or {}):
                # the same name declared in another module: its calls are kept as calls of that module
                x["copies"] = [*earlier.get("copies", []), (earlier["m"], earlier["sref"], earlier["pref"])]
            declarations[name] = x
        if i % 5000 == 0:
            logger.info("read %d of %d modules", i, len(modules))
    logger.info(
        "%d declarations with a source position; %d modules without .ilean; versions %s",
        len(declarations),
        missing,
        dict(versions),
    )
    return declarations, imports


def measure(
    constants: dict[str, dict],
    declarations: dict[str, dict],
    imports: dict[str, list[str]],
    lib: Library,
) -> dict[str, pd.DataFrame]:
    """The three tables of one library."""
    D = declarations
    resolved: dict[str, str | None] = {}

    def rep(n: str) -> str | None:
        """The declaration a constant belongs to: its nearest prefix with a source position."""
        if n in resolved:
            return resolved[n]
        x, r = n, None
        while x:
            if x in D:
                r = x
                break
            if "." not in x:
                break
            x = x.rsplit(".", 1)[0]
        resolved[n] = r
        return r

    names = sorted(D)
    idx = {n: i for i, n in enumerate(names)}
    N = len(names)
    kind = np.array([constants.get(n, {}).get("k", "def") for n in names])
    deflike = np.isin(kind, list(DEFLIKE))
    kernel_fallback = np.zeros(N, bool)
    written_s: list[set[int]] = []
    written_p: list[set[int]] = []
    exact_s: list[set[int]] = []
    own_s: list[bool] = []  # the declaration writes its own name in its statement / proof
    own_p: list[bool] = []
    exact_p: list[set[int]] = []
    for n in names:
        x = D[n]
        k = constants.get(n)
        # names written exactly as a declaration's own name (before names are resolved to a prefix)
        exact_s.append({idx[t] for t in x["sref"] if t in idx and t != n})
        exact_p.append({idx[t] for t in x["pref"] if t in idx and t != n})
        own_s.append(n in x["sref"])
        own_p.append(n in x["pref"])
        if not x["sref"] and not x["pref"] and k and (k["tc"] or k["vc"]):
            x["sref"], x["pref"] = list(k["tc"]), list(k["vc"])
            kernel_fallback[idx[n]] = True
            exact_s[-1], exact_p[-1], own_s[-1], own_p[-1] = set(), set(), False, False
            written_s.append(set())
            written_p.append(set())
        else:
            written_s.append({idx[r] for r in {rep(t) for t in x["sref"]} if r and r != n})
            written_p.append({idx[r] for r in {rep(t) for t in x["pref"]} if r and r != n})
    kernel_s = []
    for n in names:
        k = constants.get(n, {})
        # the statement starts from the written names and the constants of the kernel type: .ilean records nothing
        # for the constants behind notation such as ``/`` and ``↔``
        kernel_s.append({idx[r] for r in {rep(t) for t in k.get("tc", [])} if r and r != n})
    S = [
        list(written_s[i] | kernel_s[i])
        if not kernel_fallback[i]
        else sorted({idx[r] for r in {rep(t) for t in D[names[i]]["sref"]} if r and r != names[i]})
        for i in range(N)
    ]
    P = [
        list(written_p[i])
        if not kernel_fallback[i]
        else sorted({idx[r] for r in {rep(t) for t in D[names[i]]["pref"]} if r and r != names[i]})
        for i in range(N)
    ]
    stok = np.array([D[n]["s_tok"] for n in names], np.int64)
    ptok = np.array([D[n]["p_tok"] for n in names], np.int64)
    mod = np.array([D[n]["m"] for n in names])

    callers: list[set[int]] = [set() for _ in range(N)]
    for i in range(N):
        for j in set(S[i]) | set(P[i]):
            callers[j].add(i)
    owner = np.arange(N)
    for i in range(N):  # a theorem called by exactly one declaration of its module is that declaration's helper
        if len(callers[i]) == 1 and kind[i] == "thm" and names[i] not in lib.keep:
            c = next(iter(callers[i]))
            if mod[c] == mod[i]:
                owner[i] = c
    for _ in range(20):
        new = owner[owner]
        if (new == owner).all():
            break
        owner = new
    ptok_r = ptok.copy()
    P_r = [list(p) for p in P]
    helpers = np.zeros(N, np.int64)
    for i in range(N):
        o = owner[i]
        if o != i:
            ptok_r[o] += stok[i] + ptok[i]
            P_r[o] += S[i] + P[i]
            helpers[o] += 1

    w = (stok + ptok).astype(np.int64)
    definition_edges = [(i, j) for i in range(N) if deflike[i] for j in set(S[i] + P[i]) if deflike[j]]
    all_edges = [(i, j) for i in range(N) for j in set(S[i] + P[i])]
    dptr, ddst = csr(N, definition_edges)
    aptr, adst = csr(N, all_edges)
    in_target = matcher(lib.targets)
    roots = np.array(
        [i for i in range(N) if owner[i] == i and in_target(mod[i]) and not constants.get(names[i], {}).get("aux", False)],
        np.int64,
    )
    pos_of = {r: k for k, r in enumerate(roots)}
    sinit = [(pos_of[r], j) for r in roots for j in set(S[r]) if deflike[j]]
    pinit = [(pos_of[r], j) for r in roots for j in set(P_r[r]) if owner[j] != r]
    sptr, sdst = csr(len(roots), sinit)
    pptr, pdst = csr(len(roots), pinit)
    logger.info("%d results, %d definition edges, %d edges", len(roots), len(definition_edges), len(all_edges))
    zeros = lambda: np.zeros(N, np.int64)  # noqa: E731
    s_u = stok[roots] + cone_sums(dptr, ddst, w, sptr, sdst, roots, zeros())
    p_u = ptok_r[roots] + cone_sums(aptr, adst, w, pptr, pdst, roots, zeros())
    sa_ptr, sa_dst = csr(len(roots), [(pos_of[r], j) for r in roots for j in set(S[r])])
    sp_ptr, sp_dst = csr(len(roots), [(pos_of[r], j) for r in roots for j in set(S[r]) | {x for x in P_r[r] if owner[x] != r}])
    cone_s = cone_sums(aptr, adst, w, sa_ptr, sa_dst, roots, zeros())
    cone_sp = cone_sums(aptr, adst, w, sp_ptr, sp_dst, roots, zeros())
    p_marg = ptok_r[roots] + (cone_sp - cone_s)
    has_sorry = np.array(
        [int("sorryAx" in constants.get(n, {}).get("vc", []) or "sorryAx" in constants.get(n, {}).get("tc", [])) for n in names],
        np.int64,
    )
    own_sorry = has_sorry.copy()
    for i in range(N):
        if owner[i] != i and has_sorry[i]:
            own_sorry[owner[i]] = 1
    cone_sorry = cone_sums(aptr, adst, has_sorry, sp_ptr, sp_dst, roots, zeros())

    results = pd.DataFrame(
        {
            "library": lib.name,
            "name": names_at(names, roots),
            "module": mod[roots],
            "kind": kind[roots],
            "field": [lib.field_of(m) for m in mod[roots]],
            "S_w": stok[roots],
            "P_w_own": ptok_r[roots],
            "S_u": s_u,
            "P_u": p_u,
            "P_marg": p_marg,
            "sorry": (own_sorry[roots] == 1) | (cone_sorry > 0),
            "n_helpers": helpers[roots],
            "kernel_fallback": kernel_fallback[roots],
            "main": [names[r] in lib.main for r in roots],
        }
    )

    is_declared = matcher(lib.declared)
    declared = [i for i in range(N) if is_declared(mod[i])]
    declarations_table = pd.DataFrame(
        {
            "library": lib.name,
            "name": names_at(names, declared),
            "module": mod[declared],
            "s_tok": stok[declared],
            "p_tok": ptok[declared],
            "start_line": pd.array([D[names[i]].get("line") for i in declared], dtype="Int64"),
        }
    )
    rows: list[tuple] = []
    for i in declared:
        for j in sorted(S[i]):
            rows.append((names[i], names[j], "S", mod[i], j in exact_s[i], j in written_s[i]))
        for j in sorted(P[i]):
            rows.append((names[i], names[j], "P", mod[i], j in exact_p[i], j in written_p[i]))
        for module, statement, proof in D[names[i]].get("copies", []):  # copies of the declaration in other modules
            for part, written_by_copy in (("S", statement), ("P", proof)):
                for callee in sorted(set(written_by_copy) & idx.keys() - {names[i]}):
                    rows.append((names[i], callee, part, module, True, False))
        if own_s[i]:  # a declaration that writes its own name is a call on itself by the name of the constant
            rows.append((names[i], names[i], "S", mod[i], True, False))
        if own_p[i]:
            rows.append((names[i], names[i], "P", mod[i], True, False))
    written = pd.DataFrame(rows, columns=["caller", "callee", "part", "module", "exact", "written"])
    written.insert(0, "library", lib.name)
    own_modules = sorted({mod[i] for i in declared})
    module_imports = pd.DataFrame(
        [(lib.name, m, i) for m in own_modules for i in imports.get(m, [])], columns=["library", "module", "imported"]
    )
    return {
        "results": results,
        "declarations": declarations_table,
        "written_names": written,
        "module_imports": module_imports,
    }


def matcher(patterns: Iterable[str]) -> Callable[[str], bool]:
    """Module-name test: a pattern is a prefix, or an exact module name when it ends with ``$``."""
    exact = {p[:-1] for p in patterns if p.endswith("$")}
    prefix = tuple(p for p in patterns if not p.endswith("$")) or ("\0",)
    return lambda m: m in exact or m.startswith(prefix)


def names_at(names: list[str], index: Iterable[int]) -> list[str]:
    return [names[i] for i in index]
