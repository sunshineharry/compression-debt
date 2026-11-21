"""How callers' choice of a theorem depends on its compression debt.

Paper: Methods, "Shape and use", Eq. (eq:logit); Results, Fig. 2: odds ratio per standard deviation of debt for each
group of callers, within strata of field and period of entry; and its slope within each fifth of theorems ranked by
unfolded proof length.

The theorems are those that entered Mathlib no later than the 25th percentile of the projects' version dates, outside
the porting period. A project's calls count only for theorems that had entered by its own version date. Intervals
come from bootstrap replicates that resample the introducing commits as whole blocks.
"""

from __future__ import annotations

import logging
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ctd.analysis.bootstrap import block_weights, interval
from ctd.analysis.use.logit import coefficient

logger = logging.getLogger(__name__)

SEED = 20261102
REPLICATES = 1000
WORKERS = 7
QUINTILE_CUTS = [0.2, 0.4, 0.6, 0.8]
LINES = {"other": "y_other", "openai": "y_openai", "projects": "y_projects"}

_ctx: dict = {}


def called_by_projects(theorems: pd.DataFrame, project_calls: pd.DataFrame, versions: dict[str, str]) -> set[str]:
    """Theorems written by a project and entered Mathlib by that project's version date."""
    entry = dict(zip(theorems.name, theorems.entry_day, strict=True))
    calls = project_calls[project_calls.name.isin(entry)].drop_duplicates()
    ok = [entry[n] <= versions.get(r, "") for r, n in zip(calls.repo, calls.name, strict=True)]
    return set(calls.name[ok])


def _slopes(w: np.ndarray) -> dict:
    c = _ctx
    out = {}
    for line, y in c["y"].items():
        X = np.stack([c["z_delta"], c["z_pu"], c["z_sw"]], 1)
        out["adjusted", line] = _safe(y, X, c["layer"], w, c["n_layers"])
        for q in range(5):
            k = c["quintile"] == q
            out["quintile", line, q] = _safe(y[k], c["z_delta"][k][:, None], c["layer"][k], w[k], c["n_layers"])
    return out


def _safe(*args) -> float:
    try:
        return coefficient(*args)
    except np.linalg.LinAlgError:
        return float("nan")


def _replicate(seed_sequence) -> dict:
    rng = np.random.default_rng(seed_sequence)
    return _slopes(block_weights(rng, _ctx["commit"], _ctx["n_commits"]))


def build_scope(library: pd.DataFrame, y_other, y_openai, y_projects, p25: str) -> tuple[pd.DataFrame, dict]:
    """The theorems of the scope with the arrays the regression reads (standardized by all Mathlib theorems)."""
    z = {m: (library[m].mean(), library[m].std()) for m in ("delta", "lnsw", "lnpu")}
    scope = library.assign(y_other=y_other.values, y_openai=y_openai.values, y_projects=y_projects.values)
    scope = scope[(scope.entry_day <= p25) & (scope.period != "porting")].reset_index(drop=True)
    layer = scope.layer.astype("category").cat.codes.values.astype(np.int64)
    commit = scope.commit.astype("category").cat.codes.values.astype(np.int64)
    std = lambda col, m: (scope[col].values - z[m][0]) / z[m][1]  # noqa: E731
    cuts = np.quantile(scope.lnpu.values, QUINTILE_CUTS)
    ctx = dict(
        y={k: scope[v].values.astype(float) for k, v in LINES.items()},
        z_delta=std("delta", "delta"),
        z_pu=std("lnpu", "lnpu"),
        z_sw=std("lnsw", "lnsw"),
        layer=layer,
        n_layers=int(layer.max()) + 1,
        commit=commit,
        n_commits=int(commit.max()) + 1,
        quintile=np.digitize(scope.lnpu.values, cuts),
    )
    return scope, ctx


def adjusted_slope(ctx: dict, y: np.ndarray) -> float:
    """Coefficient of debt with ln|P|u and ln|S|w as covariates, on the unweighted scope."""
    X = np.stack([ctx["z_delta"], ctx["z_pu"], ctx["z_sw"]], 1)
    return _safe(y.astype(float), X, ctx["layer"], np.ones(len(y)), ctx["n_layers"])


def run(library: pd.DataFrame, y_other: pd.Series, y_openai: pd.Series, y_projects: pd.Series, p25: str) -> dict:
    """Slopes of debt (delta) in the logit of being called, with intervals, for the three groups of callers."""
    scope, ctx = build_scope(library, y_other, y_openai, y_projects, p25)
    _ctx.clear()
    _ctx.update(ctx)
    observed = _slopes(np.ones(len(scope)))
    seeds = np.random.SeedSequence(SEED).spawn(REPLICATES)
    with Pool(WORKERS) as pool:
        draws = pool.map(_replicate, seeds, chunksize=4)
    logger.info(
        "odds: %d theorems, %d commits, %d layers, %d replicates",
        len(scope),
        ctx["n_commits"],
        ctx["n_layers"],
        REPLICATES,
    )
    boot = {k: interval([d[k] for d in draws]) for k in observed}
    out = {
        "n": len(scope),
        "called_share": {k: float(v.mean()) for k, v in ctx["y"].items()},
        "odds_ratio": {},
        "quintile_slopes": {},
    }
    for line in LINES:
        lo, hi = boot["adjusted", line]
        coef = observed["adjusted", line]
        out["odds_ratio"][line] = {
            "slope": coef,
            "value": float(np.exp(coef)),
            "ci": [float(np.exp(lo)), float(np.exp(hi))],
        }
        out["quintile_slopes"][line] = [
            {"coef": observed["quintile", line, q], "ci": boot["quintile", line, q]} for q in range(5)
        ]
    upper = [s for line in LINES for s in out["quintile_slopes"][line][1:]]
    out["upper_four_fifths"] = {
        "slopes": len(upper),
        "negative": sum(s["coef"] < 0 for s in upper),
        "interval_below_zero": sum(s["ci"][1] < 0 for s in upper),
    }
    return out
