"""Estimators and random streams shared by the four parts of the analysis.

Paper: Methods, "Displacement between AI and human main theorems" (weighted medians: the main theorems of a human
project share a weight of one) and every confidence interval of the paper: the 2.5th and 97.5th percentiles over
``REPLICATES`` bootstrap replicates that resample whole blocks (human projects, AI main theorems, papers, or the commits
that introduce theorems; the block is named where an interval is computed). Every median of the paper is
``weighted_median`` (weight one for each theorem where nothing is weighted). Every bootstrap, random subsample and random
graph of the analysis draws from a stream named for it and seeded from ``SEED``, so each result is fixed by the code and
the tables alone.
"""

from __future__ import annotations

import zlib

import numpy as np

LOWER, UPPER = 0.025, 0.975
SEED = 20261119  # the one seed of the paper; every stream below is named and derived from it
REPLICATES = 2000  # bootstrap replicates of every confidence interval of the paper
DRAWS = 200  # equal-size subsamples of OpenAI's main theorems (Methods, "Main theorems written and theorems called")
GRAPHS = 1000  # random graphs of every null model (Methods, "Null models")
WORKERS = 7  # processes that draw replicates and random graphs; the streams are named, so results do not depend on it


def rng(name: str) -> np.random.Generator:
    """The random stream of the analysis called ``name``."""
    return np.random.default_rng(np.random.SeedSequence([SEED, zlib.crc32(name.encode())]))


def child_seeds(name: str, n: int) -> list[np.random.SeedSequence]:
    """``n`` independent seeds below the stream ``name`` (one per replicate, so replicates can run in parallel)."""
    return np.random.SeedSequence([SEED, zlib.crc32(name.encode())]).spawn(n)


def draw_blocks(generator: np.random.Generator, n: int) -> np.ndarray:
    """Indices of the blocks of one bootstrap replicate: ``n`` draws with replacement from ``n`` blocks."""
    return generator.integers(n, size=n)


def block_weights(generator: np.random.Generator, block_of: np.ndarray, n_blocks: int) -> np.ndarray:
    """Row weights of one replicate: how often each row's block was drawn in n_blocks draws with replacement."""
    return np.bincount(draw_blocks(generator, n_blocks), minlength=n_blocks)[block_of].astype(float)


def weighted_quantile(x, w, q: float = 0.5) -> float:
    """The ``q`` quantile of weighted values: the smallest value whose cumulative weight reaches ``q`` of the total."""
    order = np.argsort(x)
    x, w = np.asarray(x, float)[order], np.asarray(w, float)[order]
    cum = np.cumsum(w)
    return float(x[np.searchsorted(cum, cum[-1] * q)])


def weighted_median(x, w) -> float:
    return weighted_quantile(x, w, 0.5)


def median(x) -> float:
    """The median of the paper for unweighted values: the smallest value that half of the values do not exceed."""
    x = np.asarray(x, float)
    return weighted_quantile(x, np.ones(len(x)), 0.5)


def top_share(v: np.ndarray, percent: float = 1.0) -> float:
    """Share of the total held by the largest ``percent`` of the entries (at least one entry)."""
    v = np.sort(v)[::-1]
    k = max(int(round(len(v) * percent / 100)), 1)
    return float(v[:k].sum() / max(v.sum(), 1))


def interval(draws) -> list[float]:
    """2.5th and 97.5th percentile of the replicates, ignoring replicates that failed (NaN)."""
    a = np.asarray(draws, dtype=float)
    return [float(np.nanquantile(a, LOWER)), float(np.nanquantile(a, UPPER))]
