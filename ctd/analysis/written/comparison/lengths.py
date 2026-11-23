"""Where the written proof length of the AI main theorems lies: bare proof, supporting lemmas, whole projects.

Paper: Results, "Compression debt of the main theorems written by AI authors" (statements of five tokens or fewer, the
bare proof and the supporting lemmas, the supporting declarations of a main theorem, single main theorems longer than
human projects, the individual lemmas and the helpers of each group) and "Shortening of proofs by revision" (the two
proofs of the complete Crouzeix inequality); Fig. 4(c) and (e).

The bare proof is |P|b and the supporting lemmas are |P|w - |P|b (Eq. written). Medians of the human main theorems
weight each project equally; lengths are in tokens.
"""

from __future__ import annotations

import pandas as pd

from ctd import tables
from ctd.analysis.coordinates import lengths
from ctd.analysis.written.comparison.displacement import SHORT_STATEMENT, third_of, thirds
from ctd.statistics import median, weighted_median
from ctd.workdir import Workdir

CROUZEIX = "crouzeix"  # the release proves the complete Crouzeix inequality in two papers


def run(work: Workdir, main: pd.DataFrame, mathlib: pd.DataFrame, projects: list[str]) -> dict:
    """``main``: both samples of main theorems with coordinates; ``mathlib``: the Mathlib theorems with |P|w;
    ``projects``: the human projects of the sample."""
    a, h = main[main["sample"] == "A"], main[main["sample"] == "B"]
    cuts = thirds(main.S_w)
    mathlib_third = third_of(cuts, mathlib.S_w)
    whole = h.groupby("unit").P_w_all.first()
    supporting = lengths.development_lengths(a.name, lengths.library_graph(work, "openai")).n_reached
    out = {
        "short_statements": {  # shares of the main theorems; a human project counts once
            "A": float((a.S_w <= SHORT_STATEMENT).mean()),
            "B": float(h.weight[h.S_w <= SHORT_STATEMENT].sum() / h.weight.sum()),
        },
        "written_proof_by_third": {
            "cuts": cuts.tolist(),
            "mathlib": [median(mathlib.P_w[mathlib_third == k]) for k in range(3)],
            "B": [weighted_median(h.W[h.third == k].values, h.weight[h.third == k].values) for k in range(3)],
            "A": [median(a.W[a.third == k]) for k in range(3)],
        },
        "bare_and_supporting": {
            "A_bare": median(a.P_b),
            "B_bare": weighted_median(h.P_b.values.astype(float), h.weight.values),
            "A_supporting": median(a.W - a.P_b),
            "B_supporting": weighted_median((h.W - h.P_b).values, h.weight.values),
        },
        "supporting_declarations_median": median(supporting),
        "single_main_theorem_against_projects": {  # against the written length of the median human project
            "median_project": median(whole),
            "longer_than_median_project": float((median(whole) < a.W).mean()),
        },
        "crouzeix": {n: float(w) for n, w in zip(a.name, a.W, strict=True) if CROUZEIX in n.lower()},
        # how many Mathlib theorems reach the median debt of each sample's main theorems (the medians of Table S3)
        "mathlib_reaching_median_debt": {
            s: int((mathlib.delta >= weighted_median(g.delta.values, g.weight.values)).sum()) for s, g in (("A", a), ("B", h))
        },
    }
    out |= individual_lemmas(work, projects)
    return out


def individual_lemmas(work: Workdir, projects: list[str]) -> dict:
    """Median bare proof of a theorem and the share of declarations that are helpers (called by one declaration of their file).

    A theorem is a result of the ``results`` table of kind ``thm``; its bare proof is |P|b.
    """
    r = tables.read(tables.RESULTS, work.tables, columns=["library", "name", "kind", "n_helpers"])
    bare = lengths.bare_proofs(work, ["openai", "mathlib", *projects])
    groups = {"openai": r[r.library == "openai"], "human": r[r.library.isin(projects)], "mathlib": r[r.library == "mathlib"]}
    theorem = lambda t: t[t.kind == "thm"]  # noqa: E731
    proof = lambda t: [bare[(library, name)] for library, name in zip(t.library, t.name, strict=True) if (library, name) in bare]  # noqa: E731
    return {
        "theorem_proof_median": {g: median(proof(theorem(t))) for g, t in groups.items()},
        "helper_share": {g: float(t.n_helpers.sum() / (len(theorem(t)) + t.n_helpers.sum())) for g, t in groups.items()},
    }
