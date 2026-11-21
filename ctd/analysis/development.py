"""Written proof length of a whole development, |P|w.

Paper: Methods, "Lengths", Eq. (eq:Pw)

    |P|w(i) = |P_i|_w + sum over j in R(i) of (|S_j|_w + |P_j|_w),

where R(i) is the set of self-written declarations reachable from the proof of
i through written names, each declaration counted once. Which declarations are
self-written depends on the library (``development_keys``); everything else is
one rule, implemented once in ``development_lengths``.

Inputs are the hand-off tables of ``ctd.tables``: ``declarations`` gives
|S_j|_w and |P_j|_w (``s_tok``, ``p_tok``, helpers not merged), and
``written_names`` gives the names each declaration writes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd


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


def development_lengths(
    results: Iterable[str], declarations: pd.DataFrame, written: pd.DataFrame, keys: Mapping[str, str]
) -> pd.DataFrame:
    """|P|w for each result of one library.

    Args:
        results: names of the results.
        declarations: the ``declarations`` table of that library, indexed by name.
        written: the ``written_names`` rows of that library (caller, callee, part).
        keys: ``development_keys(declarations, ...)``.

    Returns a frame indexed by result name with ``P_w`` (|P|w) and ``n_reached``
    (|R(i)|). Both are missing for a result that has no source position or no
    development key.
    """
    declared = set(declarations.index)
    resolved = {c: resolve(c, declared) for c in set(written["callee"])}
    # R(i) is reached from i through self-written declarations only, so an edge can
    # matter only if both ends belong to the same development.
    out_all: dict[str, dict[str, None]] = {}
    out_proof: dict[str, dict[str, None]] = {}
    for caller, callee, part in zip(written["caller"], written["callee"], written["part"], strict=True):
        target = resolved[callee]
        if target is None or target == caller or caller not in keys or keys.get(target) != keys[caller]:
            continue
        out_all.setdefault(caller, {})[target] = None
        if part == "P":
            out_proof.setdefault(caller, {})[target] = None
    size = dict(zip(declarations.index, declarations["s_tok"] + declarations["p_tok"], strict=True))
    proof = dict(zip(declarations.index, declarations["p_tok"], strict=True))

    rows = []
    for i in results:
        if i not in proof or i not in keys:
            rows.append((i, None, None))
            continue
        seen: set[str] = set()
        stack = [j for j in out_proof.get(i, {}) if j != i]
        while stack:
            j = stack.pop()
            if j in seen:
                continue
            seen.add(j)
            stack.extend(x for x in out_all.get(j, {}) if x != i and x not in seen)
        rows.append((i, int(proof[i]) + sum(int(size[j]) for j in seen), len(seen)))
    frame = pd.DataFrame(rows, columns=["name", "P_w", "n_reached"]).set_index("name")
    return frame.astype({"P_w": "Int64", "n_reached": "Int64"})


def of_library(work, library: str, names: Iterable[str]) -> pd.Series:
    """|P|w of the named results of one library, from its declaration and written-name tables.

    Mathlib's dependency edges include the constants of the kernel type of a statement; for the other libraries only
    names written in the source count. Libraries other than Mathlib are one development each; a Mathlib declaration is
    in the development of the commit that introduced it.
    """
    from ctd import tables  # noqa: PLC0415

    d = tables.read(tables.DECLARATIONS, work.tables, filters=[("library", "==", library)]).set_index("name")
    w = tables.read(
        tables.WRITTEN_NAMES,
        work.tables,
        columns=["library", "caller", "callee", "part", "written"],
        filters=[("library", "==", library)],
    )
    commits = None
    if library == "mathlib":
        e = tables.read(tables.MATHLIB_ENTRIES, work.tables, columns=["name", "commit"])
        commits = dict(zip(e.name, e.commit, strict=True))
        w = w[w.part.notna() & w.callee.isin(set(d.index)) & w.caller.isin(set(d.index))]
    else:
        w = w[w.written & w.caller.notna()]
    keys = development_keys(d.assign(library=library), commits)
    return development_lengths(names, d, w, keys).P_w
