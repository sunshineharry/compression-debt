"""Summary statistics shared by the two branches of the analysis."""

from __future__ import annotations

import numpy as np


def weighted_quantile(v: np.ndarray, w: np.ndarray, q: float = 0.5) -> float:
    """Quantile of weighted values, interpolating the midpoint cumulative weights (zero weights drop out)."""
    order = np.argsort(v)
    v, w = v[order], w[order]
    keep = w > 0
    v, w = v[keep], w[keep]
    cum = (np.cumsum(w) - w / 2) / w.sum()
    return float(np.interp(q, cum, v))


def top_share(v: np.ndarray, percent: float = 1.0) -> float:
    """Share of the total held by the largest ``percent`` of the entries (at least one entry)."""
    v = np.sort(v)[::-1]
    k = max(int(round(len(v) * percent / 100)), 1)
    return float(v[:k].sum() / max(v.sum(), 1))
