"""Estimators and named random streams shared across ``ctd.analysis``."""

from __future__ import annotations

import logging
import os
import zlib
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

logger = logging.getLogger(__name__)

LOWER, UPPER = 0.025, 0.975
SEED = 20261119
REPLICATES = 2000
DRAWS = 200
GRAPHS = 1000
WORKERS = min(os.cpu_count() or 1, 8)
MAX_FAILED_SHARE = 0.05


def rng(name: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, zlib.crc32(name.encode())]))


def child_seeds(name: str, n: int) -> list[np.random.SeedSequence]:
    return np.random.SeedSequence([SEED, zlib.crc32(name.encode())]).spawn(n)


def draw_blocks(generator: np.random.Generator, n: int) -> NDArray[np.int64]:
    return generator.integers(0, n, size=n, dtype=np.int64)


def block_weights(generator: np.random.Generator, block_of: NDArray[np.intp], n_blocks: int) -> NDArray[np.float64]:
    return np.bincount(draw_blocks(generator, n_blocks), minlength=n_blocks)[block_of].astype(np.float64)


def renormalize_weights(units: Sequence[Any] | NDArray[Any], weights: ArrayLike) -> NDArray[np.float64]:
    """Rescale ``weights`` within each unit so every present unit has total weight 1.0."""
    w = np.asarray(weights, dtype=np.float64).copy()
    if len(w) == 0:
        return w
    _, inv = np.unique(np.asarray(units, dtype=object), return_inverse=True)
    totals = np.bincount(inv, weights=w)
    pos = totals[inv] > 0
    w[pos] /= totals[inv][pos]
    return w


def weighted_quantile(x: ArrayLike, w: ArrayLike, q: float = 0.5) -> float:
    xv, wv = np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64)
    keep = wv > 0
    if not keep.any():
        return float("nan")
    xv, wv = xv[keep], wv[keep]
    order = np.argsort(xv, kind="mergesort")
    xv, wv = xv[order], wv[order]
    cum = np.cumsum(wv)
    return float(xv[min(int(np.searchsorted(cum, cum[-1] * q)), len(xv) - 1)])


def weighted_median(x: ArrayLike, w: ArrayLike) -> float:
    return weighted_quantile(x, w, 0.5)


def median(x: ArrayLike) -> float:
    xv = np.asarray(x, dtype=np.float64)
    return weighted_quantile(xv, np.ones(len(xv), dtype=np.float64), 0.5)


def top_share(v: ArrayLike, percent: float = 1.0) -> float:
    """Share of positive total held by the largest ``percent``% of positive entries."""
    arr = np.asarray(v, dtype=np.float64)
    arr = arr[arr > 0]
    if len(arr) == 0:
        return 0.0
    ordered = np.sort(arr)[::-1]
    k = max(int(round(len(ordered) * percent / 100.0)), 1)
    return float(ordered[:k].sum() / ordered.sum())


def interval(draws: ArrayLike, *, label: str = "bootstrap") -> list[float]:
    a = np.asarray(draws, dtype=np.float64)
    n_bad = int(np.isnan(a).sum())
    if n_bad:
        if n_bad / len(a) > MAX_FAILED_SHARE:
            raise RuntimeError(f"{label}: {n_bad}/{len(a)} replicates failed with NaN")
        logger.warning("%s: %d/%d replicates failed with NaN", label, n_bad, len(a))
    valid = a[~np.isnan(a)]
    return [float(np.quantile(valid, LOWER)), float(np.quantile(valid, UPPER))]


def empirical_p_value(observed: float, null_draws: ArrayLike, *, lower_tail: bool = True) -> float:
    arr = np.asarray(null_draws, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    if not np.isfinite(observed) or len(valid) == 0:
        return float("nan")
    r = int((valid <= observed).sum()) if lower_tail else int((valid >= observed).sum())
    return float((r + 1) / (len(valid) + 1))
