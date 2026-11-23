"""Fewer calls to theorems with high compression debt.

Paper: Methods, "Association between compression debt and being called", Eq. (logit); Results, "Fewer calls to theorems
with high compression debt", Fig. 2; Supplementary Fig. S3; Appendix D (bins of 20 percentiles).

The analysis covers the Mathlib theorems that entered no later than the 25th percentile of the projects' version dates
(25 August 2024), outside the porting period. A project's calls count only for theorems that had entered by its own
version date. Each logit has fixed effects for the bins of field and entry period. Debt and the two lengths are
standardized over all Mathlib theorems; because delta = 2 ln|P|w - ln|S|w - ln|P|u, the coefficient b of standardized
debt with the lengths held fixed is the odds ratio exp(2 ln 2 b / sd(delta)) per doubling of the written proof length.
Intervals come from 2,000 bootstrap replicates that resample the introducing commits as whole blocks; every statistic of
one replicate uses the same weights.
"""

from __future__ import annotations

import logging
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ctd import statistics
from ctd.analysis.called.logit import coefficient
from ctd.analysis.samples import mathlib
from ctd.statistics import block_weights, child_seeds, interval, weighted_median

logger = logging.getLogger(__name__)

QUINTILE_CUTS = [0.2, 0.4, 0.6, 0.8]
LINES = {"other": "y_other", "openai": "y_openai", "projects": "y_projects"}
# ratios of odds ratios between groups, as the paper states them (numerator, denominator)
RATIOS = (("openai", "other"), ("projects", "other"), ("projects", "openai"))

_ctx: dict = {}


def _slopes(w: np.ndarray) -> dict:
    c = _ctx
    out = {}
    layer_weight = np.bincount(c["layer"], w, minlength=c["n_layers"])
    cell = c["debt_bin"] * c["n_layers"] + c["layer"]
    n = np.bincount(cell, w, minlength=5 * c["n_layers"]).reshape(5, c["n_layers"])
    mix = layer_weight[None, :] * (n > 0)  # the mix of bins of field and entry period held at its overall value
    for line, y in c["y"].items():
        X = np.stack([c["z_delta"], c["z_pu"], c["z_sw"]], 1)
        out["adjusted", line] = _safe(y, X, c["layer"], w, c["n_layers"])
        for q in range(5):
            k = c["quintile"] == q
            out["quintile", line, q] = _safe(y[k], c["z_delta"][k][:, None], c["layer"][k], w[k], c["n_layers"])
        called = y == 1
        out["percentile", line, "called"] = weighted_median(c["percentile"][called], w[called])
        out["percentile", line, "not_called"] = weighted_median(c["percentile"][~called], w[~called])
        s = np.bincount(cell, w * y, minlength=5 * c["n_layers"]).reshape(5, c["n_layers"])
        share = (np.where(n > 0, s / np.maximum(n, 1e-12), 0) * mix).sum(1) / np.maximum(mix.sum(1), 1e-12)
        for q in range(5):
            out["share", line, q] = share[q] / (np.sum(w * y) / np.sum(w))
    return out


def _safe(*args) -> float:
    try:
        return coefficient(*args)
    except np.linalg.LinAlgError:
        return float("nan")


def _replicate(seed_sequence) -> dict:
    rng = np.random.default_rng(seed_sequence)  # a seed of the stream ``association``
    return _slopes(block_weights(rng, _ctx["commit"], _ctx["n_commits"]))


def build_scope(library: pd.DataFrame, y_other, y_openai, y_projects, p25: str) -> tuple[pd.DataFrame, dict]:
    """The theorems of the scope with the arrays the regression reads (standardized by all Mathlib theorems)."""
    z = {m: (library[m].mean(), library[m].std()) for m in ("delta", "lnsw", "lnpu")}
    scope = library.assign(y_other=y_other.values, y_openai=y_openai.values, y_projects=y_projects.values)
    scope = scope[mathlib.call_scope(scope, p25)].reset_index(drop=True)
    layer = scope.layer.astype("category").cat.codes.values.astype(np.int64)
    commit = scope.commit.astype("category").cat.codes.values.astype(np.int64)
    std = lambda col, m: (scope[col].values - z[m][0]) / z[m][1]  # noqa: E731
    cuts = np.quantile(scope.lnpu.values, QUINTILE_CUTS)
    ctx = dict(
        y={k: scope[v].values.astype(float) for k, v in LINES.items()},
        z_delta=std("delta", "delta"),
        z_pu=std("lnpu", "lnpu"),
        z_sw=std("lnsw", "lnsw"),
        sd_delta=float(z["delta"][1]),
        layer=layer,
        n_layers=int(layer.max()) + 1,
        commit=commit,
        n_commits=int(commit.max()) + 1,
        quintile=np.digitize(scope.lnpu.values, cuts),
        # Fig. 2(a): percentile of debt within the theorem's bin; Fig. S3(a): bins of 20 percentiles of debt over Mathlib
        percentile=scope.groupby("layer").delta.rank(pct=True).values * 100,
        debt_bin=np.digitize(scope.delta.values, np.quantile(library.delta.values, QUINTILE_CUTS)),
    )
    return scope, ctx


def per_doubling(ctx: dict, coefficient: float) -> float:
    """Odds ratio per doubling of the written proof length from the coefficient of standardized debt."""
    return float(np.exp(2 * np.log(2) * coefficient / ctx["sd_delta"]))


def unadjusted_slope(ctx: dict, y: np.ndarray) -> float:
    """Coefficient of debt alone, on the unweighted scope."""
    return _safe(y.astype(float), ctx["z_delta"][:, None], ctx["layer"], np.ones(len(y)), ctx["n_layers"])


def adjusted_slope(ctx: dict, y: np.ndarray) -> float:
    """Coefficient of debt with ln|P|u and ln|S|w as covariates, on the unweighted scope."""
    X = np.stack([ctx["z_delta"], ctx["z_pu"], ctx["z_sw"]], 1)
    return _safe(y.astype(float), X, ctx["layer"], np.ones(len(y)), ctx["n_layers"])


def run(library: pd.DataFrame, y_other: pd.Series, y_openai: pd.Series, y_projects: pd.Series, p25: str) -> dict:
    """Odds ratios per doubling for the three groups of authors, their ratios, Fig. 2(a) and Fig. S3, with intervals."""
    scope, ctx = build_scope(library, y_other, y_openai, y_projects, p25)
    _ctx.clear()
    _ctx.update(ctx)
    observed = _slopes(np.ones(len(scope)))
    seeds = child_seeds("association", statistics.REPLICATES)
    with Pool(statistics.WORKERS) as pool:
        draws = pool.map(_replicate, seeds, chunksize=4)
    logger.info(
        "calls: %d theorems, %d commits, %d bins, %d replicates",
        len(scope),
        ctx["n_commits"],
        ctx["n_layers"],
        statistics.REPLICATES,
    )
    boot = {k: interval([d[k] for d in draws]) for k in observed}
    doubling = lambda b: per_doubling(ctx, b)  # noqa: E731
    out: dict = {
        "theorems": len(scope),
        "called_share": {k: float(v.mean()) for k, v in ctx["y"].items()},
        "sd_delta": ctx["sd_delta"],
        "odds_ratio_per_doubling": {},
        "ratio_of_odds_ratios": {},
        "percentile_median": {},
        "share_by_debt_bin": {},
        "slope_by_unfolded_bin": {},
    }
    for line in LINES:
        lo, hi = boot["adjusted", line]
        out["odds_ratio_per_doubling"][line] = {
            "value": doubling(observed["adjusted", line]),
            "ci": [doubling(lo), doubling(hi)],
        }
        out["percentile_median"][line] = {
            kind: {"value": float(observed["percentile", line, kind]), "ci": boot["percentile", line, kind]}
            for kind in ("called", "not_called")
        }
        out["share_by_debt_bin"][line] = [
            {"value": float(observed["share", line, q]), "ci": boot["share", line, q]} for q in range(5)
        ]
        out["slope_by_unfolded_bin"][line] = [
            {
                "value": observed["quintile", line, q] / ctx["sd_delta"],
                "ci": [x / ctx["sd_delta"] for x in boot["quintile", line, q]],
            }
            for q in range(5)
        ]
    for a, b in RATIOS:
        difference = [d["adjusted", a] - d["adjusted", b] for d in draws]
        lo, hi = interval(difference)
        out["ratio_of_odds_ratios"][f"{a}/{b}"] = {
            "value": doubling(observed["adjusted", a] - observed["adjusted", b]),
            "ci": [doubling(lo), doubling(hi)],
        }
    upper = [s for line in LINES for s in out["slope_by_unfolded_bin"][line][1:]]
    out["slopes_above_shortest_fifth"] = {
        "slopes": len(upper),
        "negative": sum(s["value"] < 0 for s in upper),
        "interval_below_zero": sum(s["ci"][1] < 0 for s in upper),
    }
    return out
