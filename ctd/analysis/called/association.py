"""Fewer calls to theorems with high compression debt.

Paper: Methods, Eq. (logit); Results, Fig. 2; Supplementary Fig. S3, Appendix D and Table S2. Logits over the theorems of
the analysis of calls with fixed effects for the bins of field and entry period; debt and the lengths are standardized over
all Mathlib theorems, so the coefficient b of debt gives the odds ratio exp(2 ln 2 b / sd(delta)) per doubling of |P|w.
Intervals resample introducing commits. Table S2 refits with debt from another written length or other covariates.
"""

import logging
from dataclasses import dataclass
from multiprocessing import Pool
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit

from ctd import statistics, tables
from ctd.analysis import metrics
from ctd.analysis.data import AnalysisData

logger = logging.getLogger(__name__)

LINES = {"other": "y_other", "openai": "y_openai", "projects": "y_projects"}
RATIOS = (("openai", "other"), ("projects", "other"), ("projects", "openai"))  # ratios of odds ratios the paper states
FIFTHS = (0.2, 0.4, 0.6, 0.8)
IDENTITY_WORDS = frozenset({"eq", "iff", "comm", "assoc"})  # Mathlib's naming words for identities
NEWTON_STEPS, CONVERGED, STEP_CLIP = 30, 1e-6, 5.0
Floats = NDArray[np.float64]
Ints = NDArray[np.intp]


def logit_coefficient(y: Floats, X: Floats, stratum: Ints, w: Floats, n_strata: int) -> float:
    """Coefficient of X[:, 0] in a logit with stratum intercepts (strata without variation drop out); NaN if unconverged."""
    n1, n = np.bincount(stratum, w * y, minlength=n_strata), np.bincount(stratum, w, minlength=n_strata)
    ok = (n > 0) & (n1 > 0) & (n1 < n)
    keep = ok[stratum] & (w > 0)
    y, X, stratum, w = y[keep], X[keep], stratum[keep], w[keep]
    b, a = np.zeros(X.shape[1]), np.zeros(n_strata)
    a[ok] = np.log(n1[ok] / (n[ok] - n1[ok]))
    for _ in range(NEWTON_STEPS):
        mu = expit(a[stratum] + X @ b)
        v = np.maximum(w * mu * (1 - mu), 1e-10)
        g = w * (y - mu)
        g_s, v_s = np.bincount(stratum, g, minlength=n_strata), np.maximum(np.bincount(stratum, v, minlength=n_strata), 1e-10)
        xv = np.stack([np.bincount(stratum, v * X[:, j], minlength=n_strata) for j in range(X.shape[1])], 1)
        try:
            db = np.linalg.solve((X * v[:, None]).T @ X - (xv.T / v_s) @ xv, X.T @ g - xv.T @ (g_s / v_s))
        except np.linalg.LinAlgError:
            return float("nan")
        a += np.clip(np.where(ok, (g_s - xv @ db) / v_s, 0), -STEP_CLIP, STEP_CLIP)
        b += db
        if np.abs(db).max() < CONVERGED:
            return float(b[0])
    return float("nan")


def per_doubling(b: float, sd: float) -> float:
    """Odds ratio per doubling of the written proof length from the coefficient of standardized debt."""
    return float(np.exp(2 * np.log(2) * b / sd))


@dataclass(frozen=True)
class Design:
    X: Floats  # standardized debt, ln|P|u, ln|S|w, then any further covariates
    layer: Ints
    n_layers: int
    commit: Ints
    n_commits: int
    y: dict[str, Floats]


def design(
    frame: pd.DataFrame, written: str, z: dict[str, Any], extra: Floats | None = None, lines: tuple[str, ...] = tuple(LINES)
) -> Design:
    """The logit of Eq. (logit) on ``frame`` with debt from the written length ``written``."""
    debt = metrics.coordinates(frame["S_w"], frame["S_u"], frame["P_u"], frame[written].to_numpy(dtype=float))["delta"].to_numpy()
    columns = [(x - z[c][0]) / z[c][1] for c, x in (("delta", debt), *((c, frame[c].to_numpy()) for c in ("lnpu", "lnsw")))]
    layer, layers = pd.factorize(frame["layer"], sort=True)
    commit, commits = pd.factorize(frame["commit"], sort=True)
    X = np.column_stack(columns + ([extra] if extra is not None else []))
    y = {line: frame[LINES[line]].to_numpy(dtype=float) for line in lines}
    return Design(X, layer.astype(np.intp), len(layers), commit.astype(np.intp), len(commits), y)


def debt_slope(d: Design, y: Floats, *, adjusted: bool = True, w: Floats | None = None) -> float:
    """Coefficient of standardized debt, with the lengths and covariates held fixed (``adjusted``) or alone."""
    return logit_coefficient(y, d.X if adjusted else d.X[:, :1], d.layer, np.ones(len(y)) if w is None else w, d.n_layers)


def baseline(data: AnalysisData) -> tuple[pd.DataFrame, Design, dict[str, Any]]:
    """The theorems of the analysis of calls, their design, and the means and sds over all Mathlib theorems."""
    t = data.theorems
    z = {c: (float(np.mean(x)), float(np.std(x, ddof=1))) for c in ("delta", "lnsw", "lnpu", "lnpb") for x in [t[c].to_numpy()]}
    scope = tables.rows(t, t["in_scope"]).reset_index(drop=True)
    return scope, design(scope, "P_w", z), z


Bins = tuple[Floats, Ints, Ints]  # Fig. 2(a): percentile of debt in its bin; Fig. S3: fifth of debt (Mathlib), of |P|u


def _main(d: Design, bins: Bins, w: Floats) -> dict[tuple[Any, ...], float]:
    out: dict[tuple[Any, ...], float] = {}
    percentile, debt_fifth, length_fifth = bins
    cell = debt_fifth * d.n_layers + d.layer
    n = np.bincount(cell, w, minlength=5 * d.n_layers).reshape(5, d.n_layers)
    mix = np.bincount(d.layer, w, minlength=d.n_layers)[None, :] * (n > 0)  # the mix of bins held at its overall value
    for line, y in d.y.items():
        out["adjusted", line] = debt_slope(d, y, w=w)
        for q in range(5):
            k = length_fifth == q
            out["fifth", line, q] = logit_coefficient(y[k], d.X[k, :1], d.layer[k], w[k], d.n_layers)
        called = y == 1
        out["percentile", line, "called"] = statistics.weighted_median(percentile[called], w[called])
        out["percentile", line, "not_called"] = statistics.weighted_median(percentile[~called], w[~called])
        s = np.bincount(cell, w * y, minlength=5 * d.n_layers).reshape(5, d.n_layers)
        share = (np.where(n > 0, s / np.maximum(n, 1e-12), 0) * mix).sum(1) / np.maximum(mix.sum(1), 1e-12)
        for q in range(5):
            out["share", line, q] = share[q] / (np.sum(w * y) / np.sum(w))
    return out


_worker: dict[str, Any] = {}


def _start(main: tuple[Design, Bins], specs: dict[str, Design]) -> None:
    _worker["main"], _worker["specs"] = main, specs


def _replicate(task: tuple[str, np.random.SeedSequence]) -> tuple[str, dict[Any, float]]:
    key, seed = task
    d, bins = _worker["main"] if key == "baseline" else (_worker["specs"][key], None)
    w = statistics.block_weights(np.random.default_rng(seed), d.commit, d.n_commits)
    return key, _main(d, bins, w) if bins is not None else {line: debt_slope(d, y, w=w) for line, y in d.y.items()}


def roles(frame: pd.DataFrame) -> Floats:
    words = [set(x.rsplit(".", 1)[-1].split("_")) for x in frame["name"]]
    keyword, names = frame["keyword"].to_numpy(), np.log1p(frame["statement_names"].fillna(0).to_numpy(dtype=float))
    simp, identity = frame["simp"].fillna(False).to_numpy(dtype=float), np.array([float(bool(IDENTITY_WORDS & w)) for w in words])
    return np.column_stack([simp, keyword == "lemma", keyword == "instance", identity, names]).astype(float)


def _specifications(data: AnalysisData, scope: pd.DataFrame, z: dict[str, Any]) -> tuple[dict[str, Design], dict[str, float]]:
    t = data.theorems
    simp = scope["simp"].fillna(False).to_numpy(dtype=bool)
    unchanged = scope["unchanged"].to_numpy(dtype=bool)
    role = roles(scope)
    lnpb = ((scope["lnpb"].to_numpy() - z["lnpb"][0]) / z["lnpb"][1])[:, None]
    by_directory = scope.assign(layer=scope["directory"] + "|" + scope["period"])
    specs = {
        "role": design(scope, "P_w", z, role),
        "no_simp": design(tables.rows(scope, ~simp), "P_w", z),
        "unchanged": design(tables.rows(scope, unchanged), "P_w", z),
        "all_entry_dates": design(tables.rows(t, t["period"] != "porting"), "P_w", z, lines=("other", "openai")),
        "directory": design(by_directory, "P_w", z),
        "bare_proof": design(scope, "P_b", z),
        "supporting_only": design(scope, "P_w", z, lnpb),
        "last_edit": design(tables.rows(scope, scope["P_w_blame"] > 0), "P_w_blame", z),
    }
    keyword = scope["keyword"].to_numpy()
    shares = {"simp": simp.mean(), "lemma": np.mean(keyword == "lemma"), "instance": np.mean(keyword == "instance")}
    return specs, {k: float(v) for k, v in (shares | {"identity_name": role[:, 3].mean(), "unchanged": unchanged.mean()}).items()}


def _estimate(value: float, draws: list[float], sd: float, label: str) -> dict[str, Any]:
    lo, hi = statistics.interval(draws, label=label)
    return {"value": per_doubling(value, sd), "ci": [per_doubling(lo, sd), per_doubling(hi, sd)]}


def run(data: AnalysisData) -> dict[str, Any]:
    """Odds ratios per doubling for the three groups, their ratios, Fig. 2(a), Fig. S3 and Table S2, with intervals."""
    scope, d, z = baseline(data)
    sd = z["delta"][1]
    lnpu = scope["lnpu"].to_numpy()
    bins = (
        scope.groupby("layer")["delta"].rank(pct=True).to_numpy() * 100,
        np.digitize(scope["delta"].to_numpy(), np.quantile(data.theorems["delta"].to_numpy(), FIFTHS)),
        np.digitize(lnpu, np.quantile(lnpu, FIFTHS)),
    )
    specs, shares = _specifications(data, scope, z)
    observed = _main(d, bins, np.ones(len(scope)))
    keys = ("baseline", *specs)
    tasks = [(key, s) for key in keys for s in statistics.child_seeds(f"association/{key}", statistics.REPLICATES)]
    with Pool(statistics.WORKERS, initializer=_start, initargs=((d, bins), specs)) as pool:
        replicates = pool.map(_replicate, tasks, chunksize=4)
    draws = {key: [x for k, x in replicates if k == key] for key in keys}
    logger.info("calls: %d theorems, %d commits, %d bins", len(scope), d.n_commits, d.n_layers)
    base = draws["baseline"]
    ci = {k: statistics.interval([x[k] for x in base], label=f"association {k}") for k in observed}
    at = lambda *k: {"value": observed[k], "ci": ci[k]}  # noqa: E731
    odds = {line: _estimate(observed["adjusted", line], [x["adjusted", line] for x in base], sd, line) for line in LINES}
    per_unit = lambda k: {"value": observed[k] / sd, "ci": [c / sd for c in ci[k]]}  # noqa: E731  # slopes per unit of debt
    slopes = {g: [per_unit(("fifth", g, q)) for q in range(5)] for g in LINES}
    upper = [s for line in LINES for s in slopes[line][1:]]
    negative, below = sum(s["value"] < 0 for s in upper), sum(s["ci"][1] < 0 for s in upper)
    table = {"baseline": {"theorems": len(scope), "odds_ratio_per_doubling": odds}}
    for key, s in specs.items():
        fits = {line: _estimate(debt_slope(s, y), [x[line] for x in draws[key]], sd, key) for line, y in s.y.items()}
        table[key] = {"theorems": len(s.layer), "odds_ratio_per_doubling": fits}
    difference = lambda x, a, b: x["adjusted", a] - x["adjusted", b]  # noqa: E731
    return {
        "theorems": len(scope),
        "odds_ratio_per_doubling": odds,
        "odds_lower_per_doubling": {line: 1 - odds[line]["value"] for line in LINES},
        "ratio_of_odds_ratios": {f"{a}/{b}": _estimate(difference(observed, a, b), [difference(x, a, b) for x in base], sd, a)
                                 for a, b in RATIOS},
        "percentile_median": {line: {k: at("percentile", line, k) for k in ("called", "not_called")} for line in LINES},
        "share_by_debt_bin": {line: [at("share", line, q) for q in range(5)] for line in LINES},
        "slope_by_unfolded_bin": slopes,
        "slopes_above_shortest_fifth": {"slopes": len(upper), "negative": negative, "interval_below_zero": below},
        "table_s2": table,
        "role_shares": shares,
    }
