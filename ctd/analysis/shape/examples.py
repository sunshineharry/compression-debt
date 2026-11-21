"""Lengths and coordinates of the worked examples of the paper.

Paper: Results, "Measuring shape and use of one result" (Fig. 1: the mean value theorem) and Supplementary Section
"A short statement can carry a long proof" (Fermat's last theorem for n = 3 and n = 0, a statement of three tokens),
with OpenAI's circulant Hadamard result as the worked contrast (Fig. 4a, b).
"""

from __future__ import annotations

from ctd.analysis import library
from ctd.analysis.comparison import human_main_results, openai_main_results, with_coordinates
from ctd.workdir import Workdir

MEAN_VALUE_THEOREM = "exists_hasDerivAt_eq_slope"
FERMAT = ("fermatLastTheoremThree", "fermatLastTheoremFor_zero")
CIRCULANT_HADAMARD = "OAI.CirculantHadamard.exists_iff_order_one_or_four"


def run(work: Workdir) -> dict:
    m = library.load(work).set_index("name")
    v = m.loc[MEAN_VALUE_THEOREM]
    three, zero = m.loc[FERMAT[0]], m.loc[FERMAT[1]]
    if three.S_w != zero.S_w:
        raise ValueError("the two Fermat statements must have the same written length")
    a = with_coordinates(openai_main_results(work), human_main_results(work, "primary"))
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
            "P_w_own": int(v.P_w_own),
        },
        "fermat": {
            "S_w": int(three.S_w),
            "n3_P_w": int(three.P_w),
            "n0_P_w": int(zero.P_w),
            "D_difference": float(three.D - zero.D),
        },
        "circulant_hadamard": {
            "S_w": int(c.S_w),
            "P_w": int(c.W),
            "C": float(c.C),
            "T": float(c["T"]),
            "D": float(c.D),
            "delta": float(c.delta),
        },
    }
