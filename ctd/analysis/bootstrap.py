"""Whole-block resampling and percentile intervals used by every interval of the paper.

Paper: Methods, "Shape displacement", "Shape and use", "Written and used positions": intervals are the 2.5th and
97.5th percentiles over bootstrap replicates that resample whole blocks (projects, commits or results).
"""

from __future__ import annotations

import numpy as np

LOWER, UPPER = 0.025, 0.975


def interval(draws) -> list[float]:
    """2.5th and 97.5th percentile of the replicates, ignoring replicates that failed (NaN)."""
    a = np.asarray(draws, dtype=float)
    return [float(np.nanquantile(a, LOWER)), float(np.nanquantile(a, UPPER))]


def block_weights(rng: np.random.Generator, block_of: np.ndarray, n_blocks: int) -> np.ndarray:
    """Row weights of one replicate: how often each row's block was drawn in n_blocks draws with replacement."""
    return np.bincount(rng.integers(n_blocks, size=n_blocks), minlength=n_blocks)[block_of].astype(float)
