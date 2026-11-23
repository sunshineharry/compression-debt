"""Lengths and coordinates of the worked examples.

Paper: Table 1 and Fig. 1 (the mean value theorem: its lengths, the bare proof and the one lemma written for it, C, T, D
and the debt); Results, the circulant Hadamard conjecture of OpenAI's release (a statement of nearly the same length,
a debt almost 10 higher); Supplementary Appendix B and Fig. S2 (Fermat's Last Theorem for exponents 3 and 0: statements
of three tokens, proofs of 1,506 and 11 tokens); Supplementary Table S1 (the coordinates of one Mathlib theorem at each
corner of the cube).
"""

from __future__ import annotations

import pandas as pd

MEAN_VALUE_THEOREM = "exists_hasDerivAt_eq_slope"
FERMAT = ("fermatLastTheoremThree", "fermatLastTheoremFor_zero")
CIRCULANT_HADAMARD = "OAI.CirculantHadamard.exists_iff_order_one_or_four"
CORNERS = (  # Supplementary Table S1: an example of each of the eight kinds of theorems, in the order of the table
    "Set.Infinite.not_finite",
    "IsCompact.isBounded",
    "Multiset.card_powersetCard",
    "Real.pi_gt_d20",
    "WellFounded.exists_well_order_ge",
    "CauSeq.cauchy",
    "zorn_subset",
    "Nat.Prime.irrational_sqrt",
)


def run(mathlib: pd.DataFrame, main: pd.DataFrame) -> dict:
    """``mathlib``: the Mathlib theorems with coordinates; ``main``: both samples of main theorems with coordinates."""
    m = mathlib.set_index("name")
    v = m.loc[MEAN_VALUE_THEOREM]
    three, zero = m.loc[FERMAT[0]], m.loc[FERMAT[1]]
    if three.S_w != zero.S_w:
        raise ValueError("the two Fermat statements must have the same written length")
    a = main
    c = a[(a["sample"] == "A") & (a.name == CIRCULANT_HADAMARD)].iloc[0]
    return {
        "mean_value_theorem": {
            "S_w": int(v.S_w),
            "P_w": int(v.P_w),
            "S_u": int(v.S_u),
            "P_u": int(v.P_u),
            "C": float(v.C),
            "T": float(v["T"]),
            "D": float(v.D),
            "delta": float(v.delta),
            "P_b": int(v.P_b),
        },
        "fermat": {
            "S_w": int(three.S_w),
            "n3_P_w": int(three.P_w),
            "n0_P_w": int(zero.P_w),
            "D_difference": float(three.D - zero.D),
        },
        "corners": {n: {c: float(m.loc[n, c]) for c in ("C", "T", "D")} for n in CORNERS},
        "circulant_hadamard": {
            "S_w": int(c.S_w),
            "P_w": int(c.W),
            "C": float(c.C),
            "T": float(c["T"]),
            "D": float(c.D),
            "delta": float(c.delta),
        },
    }
