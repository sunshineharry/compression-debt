"""Unfolded lengths: sums over dependency cones.

Paper: Methods, "Written and unfolded lengths". The unfolded length of a statement or proof is its token count plus the
token count of every declaration in its dependency cone, each counted once, down to Lean's core library.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def cone_sums(ptr, dst, w, sptr, sdst, roots, stamp):
    res = np.zeros(len(roots), np.int64)
    stack = np.empty(len(w), np.int64)
    for r in range(len(roots)):
        mark = r + 1
        top = 0
        tot = 0
        for e in range(sptr[r], sptr[r + 1]):
            v = sdst[e]
            if stamp[v] != mark:
                stamp[v] = mark
                stack[top] = v
                top += 1
        while top > 0:
            top -= 1
            v = stack[top]
            tot += w[v]
            for e in range(ptr[v], ptr[v + 1]):
                x = dst[e]
                if stamp[x] != mark:
                    stamp[x] = mark
                    stack[top] = x
                    top += 1
        res[r] = tot
    return res


def csr(n, pairs):
    if len(pairs) == 0:
        return np.zeros(n + 1, np.int64), np.zeros(0, np.int64)
    pairs = np.unique(np.asarray(pairs, np.int64), axis=0)
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, pairs[:, 0] + 1, 1)
    return np.cumsum(ptr), pairs[:, 1].copy()
