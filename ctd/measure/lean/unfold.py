"""Unfolded lengths: token counts summed over dependency cones, each declaration once, down to Lean's core library.

Paper: Methods, "Written and unfolded lengths"."""

import numpy as np
from numba import njit
from numpy.typing import NDArray

Ints = NDArray[np.int64]


@njit(cache=True)
def cone_sums(ptr: Ints, dst: Ints, w: Ints, sptr: Ints, sdst: Ints, roots: Ints, stamp: Ints) -> Ints:
    """Per ``roots[r]``, ``w`` summed over nodes reachable from seeds ``sdst[sptr[r]:sptr[r+1]]`` in the CSR graph ``(ptr, dst)``:
    each node once, the root never (even on a cycle). ``stamp``: zeros, one per node."""
    res = np.zeros(len(roots), np.int64)
    stack = np.empty(len(w), np.int64)
    for r in range(len(roots)):
        mark = r + 1
        stamp[roots[r]] = mark
        top = 0
        for e in range(sptr[r], sptr[r + 1]):
            if stamp[sdst[e]] != mark:
                stamp[sdst[e]] = mark
                stack[top] = sdst[e]
                top += 1
        while top > 0:
            top -= 1
            v = stack[top]
            res[r] += w[v]
            for e in range(ptr[v], ptr[v + 1]):
                if stamp[dst[e]] != mark:
                    stamp[dst[e]] = mark
                    stack[top] = dst[e]
                    top += 1
    return res


def csr(n: int, pairs: list[tuple[int, int]]) -> tuple[Ints, Ints]:
    """Compressed sparse rows of ``n`` nodes from (source, target) pairs, duplicates dropped."""
    ptr = np.zeros(n + 1, np.int64)
    if not pairs:
        return ptr, np.zeros(0, np.int64)
    edges = np.unique(np.asarray(pairs, np.int64), axis=0)
    np.add.at(ptr, edges[:, 0] + 1, 1)
    return np.cumsum(ptr), edges[:, 1].copy()
