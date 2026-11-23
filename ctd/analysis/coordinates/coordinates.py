"""Coordinates of a result's shape and its compression debt.

Paper: Methods, "Coordinates of compression and compression debt", Eqs. (coordinates-i) and (debt-level):

    C = ln(|S|_u / |S|_w)
    T = ln(max(|P|_u, |P|w) / |P|w)
    D = ln(|P|w / |S|_w)
    delta = D - T,   L = (C + T + D) / 3,   tau = T - C,

Every length is floored at one token so that an empty statement or proof has a
finite logarithm. The maximum in T keeps T >= 0 when a development's written
length exceeds the unfolded length of its main proof.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COORDINATES = ("C", "T", "D", "delta", "L", "tau")


def log_length(x) -> np.ndarray:
    """ln of a length in tokens, floored at one token."""
    return np.log(np.maximum(np.asarray(x, dtype=float), 1.0))


def coordinates(S_w, S_u, P_u, P_w) -> pd.DataFrame:
    """C, T, D, delta, L, tau from the lengths; P_w is |P|w of the development (Eq. written)."""
    s_w, s_u, p_u, p_w = (log_length(x) for x in (S_w, S_u, P_u, P_w))
    C = s_u - s_w
    T = np.maximum(p_u, p_w) - p_w
    D = p_w - s_w
    index = S_w.index if isinstance(S_w, pd.Series) else None
    out = {"C": C, "T": T, "D": D, "delta": D - T, "L": (C + T + D) / 3, "tau": T - C}
    return pd.DataFrame(out, index=index)
