"""Fixed-effects logistic regression with stratum intercepts.

Paper: Methods, "Association between compression debt and being called", Eq. (logit). The intercepts of the strata are
eliminated block by block in a Newton iteration; strata without a variation in the outcome (all zero or all one under
the weights of a bootstrap replicate) drop out, as in a conditional likelihood.
"""

from __future__ import annotations

import numpy as np

NEWTON_STEPS = 30
CONVERGED = 1e-6
STEP_CLIP = 5.0


def coefficient(y: np.ndarray, X: np.ndarray, stratum: np.ndarray, w: np.ndarray, n_strata: int) -> float:
    """Coefficient of the first column of X.

    Args:
        y: outcome, 0 or 1.
        X: covariates, one column each; the coefficient of column 0 is returned.
        stratum: integer code of each row's stratum, below n_strata.
        w: row weights (bootstrap multiplicities; ones for the observed sample).
    """
    n1 = np.bincount(stratum, w * y, minlength=n_strata)
    n = np.bincount(stratum, w, minlength=n_strata)
    ok = (n > 0) & (n1 > 0) & (n1 < n)
    keep = ok[stratum] & (w > 0)
    y, X, stratum, w = y[keep], X[keep], stratum[keep], w[keep]
    b = np.zeros(X.shape[1])
    a = np.zeros(n_strata)
    a[ok] = np.log(n1[ok] / (n[ok] - n1[ok]))
    for _ in range(NEWTON_STEPS):
        eta = a[stratum] + X @ b
        mu = 1 / (1 + np.exp(-eta))
        v = np.maximum(w * mu * (1 - mu), 1e-10)
        g = w * (y - mu)
        g_s = np.bincount(stratum, g, minlength=n_strata)
        v_s = np.maximum(np.bincount(stratum, v, minlength=n_strata), 1e-10)
        xv = np.stack([np.bincount(stratum, v * X[:, j], minlength=n_strata) for j in range(X.shape[1])], 1)
        hessian = (X * v[:, None]).T @ X - (xv.T / v_s) @ xv
        gradient = X.T @ g - xv.T @ (g_s / v_s)
        db = np.linalg.solve(hessian, gradient)
        da = (g_s - xv @ db) / v_s
        da[~ok] = 0
        a += np.clip(da, -STEP_CLIP, STEP_CLIP)
        b += db
        if np.abs(db).max() < CONVERGED:
            break
    return float(b[0])
