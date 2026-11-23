"""Robustness of the association with being called under alternative specifications.

Paper: Supplementary Appendix D and Table S2; Fig. 2(b) (light circles: the role of the theorem also held fixed);
Results, "Fewer calls to theorems with high compression debt" (the 8,010 theorems unchanged since entry, the bare proof).

Every row fits the logit of Eq. (logit) with the bins of field and entry period, debt recomputed from the row's written
proof length X as 2 ln X - ln|S|w - ln max(|P|u, X) and standardized like the main analysis, and the two lengths held
fixed. The rows:

- role: five indicators of a theorem's role added (a simplification lemma, the keyword ``lemma``, an instance, a name that
  describes an identity, the logarithm of one plus the names written in the statement);
- no simplification lemmas: the theorems marked ``simp`` removed;
- unchanged since entry: only the theorems whose every line was last changed by the commit that introduced them;
- all entry dates: every theorem outside the porting period (the human projects can call only what entered by their
  version dates, so their line is left out);
- bare proof: X is the bare proof length |P|b;
- supporting lemmas by the name's line: X is |P|w with the supporting declarations taken from the last commit that
  changed the line with the theorem's name instead of the introducing commit.

Intervals resample the introducing commits, as in the main analysis (``association``).
"""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

from ctd import statistics
from ctd.analysis.called import association
from ctd.analysis.coordinates.coordinates import log_length
from ctd.analysis.samples import mathlib
from ctd.statistics import child_seeds, interval

# Words that Mathlib's naming convention uses for an equation, an equivalence, commutativity and associativity
IDENTITY_WORDS = {"eq", "iff", "comm", "assoc"}

_specs: dict = {}


def roles(frame: pd.DataFrame) -> np.ndarray:
    last = frame.name.str.rsplit(".", n=1).str[-1]
    return np.stack(
        [
            frame.simp.fillna(False).astype(float).values,
            (frame.keyword == "lemma").astype(float).values,
            (frame.keyword == "instance").astype(float).values,
            np.array([float(bool(IDENTITY_WORDS & set(x.split("_")))) for x in last]),
            np.log1p(frame.statement_names.fillna(0).values.astype(float)),
        ],
        1,
    )


def _design(frame: pd.DataFrame, written: np.ndarray, z: dict, extra: np.ndarray | None) -> np.ndarray:
    debt = 2 * log_length(written) - log_length(frame.S_w) - log_length(np.maximum(frame.P_u.values.astype(float), written))
    columns = [(debt - z["delta"][0]) / z["delta"][1]]
    columns += [(frame[c].values - z[c][0]) / z[c][1] for c in ("lnpu", "lnsw")]
    return np.column_stack(columns + ([extra] if extra is not None else []))


def _spec(frame: pd.DataFrame, written, z: dict, extra=None, lines=tuple(association.LINES)) -> dict:
    frame = frame.reset_index(drop=True)
    layer = frame.layer.astype("category").cat.codes.values.astype(np.int64)
    commit = frame.commit.astype("category").cat.codes.values.astype(np.int64)
    return {
        "n": len(frame),
        "X": _design(frame, np.asarray(written, float), z, extra),
        "layer": layer,
        "n_layers": int(layer.max()) + 1,
        "commit": commit,
        "n_commits": int(commit.max()) + 1,
        "y": {line: frame[association.LINES[line]].values.astype(float) for line in lines},
    }


def _fit(key: str, w: np.ndarray) -> dict[str, float]:
    s = _specs[key]
    return {line: association._safe(y, s["X"], s["layer"], w, s["n_layers"]) for line, y in s["y"].items()}


def _replicate(task) -> tuple[str, dict[str, float]]:
    key, seed_sequence = task
    s = _specs[key]
    rng = np.random.default_rng(seed_sequence)
    weights = np.bincount(rng.integers(s["n_commits"], size=s["n_commits"]), minlength=s["n_commits"])[s["commit"]]
    return key, _fit(key, weights.astype(float))


def run(library: pd.DataFrame, p25: str, baseline: dict) -> dict:
    """Table S2. ``library``: every Mathlib theorem with its callers (y columns), role, blame and alternative lengths;
    ``baseline``: the main analysis (its first row)."""
    z = {m: (library[m].mean(), library[m].std()) for m in ("delta", "lnsw", "lnpu")}
    scope = library[mathlib.call_scope(library, p25)].reset_index(drop=True)
    simp = scope.simp.fillna(False).values.astype(bool)
    unchanged = np.array(
        [
            list(c) == [x] if isinstance(c, list | np.ndarray) else False
            for c, x in zip(scope.line_commits, scope.commit, strict=True)
        ]
    )
    outside_port = library[library.period != "porting"]
    by_name_line = scope[scope.P_w_by_name_line.fillna(0) > 0]
    _specs.clear()
    _specs["role"] = _spec(scope, scope.P_w, z, roles(scope))
    _specs["no_simp"] = _spec(scope[~simp], scope.P_w[~simp], z)
    _specs["unchanged"] = _spec(scope[unchanged], scope.P_w[unchanged], z)
    _specs["all_entry_dates"] = _spec(outside_port, outside_port.P_w, z, lines=("other", "openai"))
    _specs["bare_proof"] = _spec(scope, scope.P_b.fillna(0), z)
    _specs["supporting_by_name_line"] = _spec(by_name_line, by_name_line.P_w_by_name_line, z)
    tasks = [(key, s) for key in _specs for s in child_seeds(f"robustness/{key}", statistics.REPLICATES)]
    with Pool(statistics.WORKERS) as pool:
        draws = pool.map(_replicate, tasks, chunksize=4)
    sd = float(z["delta"][1])
    doubling = lambda b: float(np.exp(2 * np.log(2) * b / sd))  # noqa: E731
    out = {"baseline": {"theorems": baseline["theorems"], "odds_ratio_per_doubling": baseline["odds_ratio_per_doubling"]}}
    for key, s in _specs.items():
        estimate = _fit(key, np.ones(s["n"]))
        out[key] = {"theorems": s["n"], "odds_ratio_per_doubling": {}}
        for line in s["y"]:
            lo, hi = interval([d[line] for k, d in draws if k == key])
            out[key]["odds_ratio_per_doubling"][line] = {"value": doubling(estimate[line]), "ci": [doubling(lo), doubling(hi)]}
    out["shares"] = {
        "simp": float(simp.mean()),
        "lemma": float((scope.keyword == "lemma").mean()),
        "instance": float((scope.keyword == "instance").mean()),
        "identity_name": float(roles(scope)[:, 3].mean()),
        "unchanged": float(unchanged.mean()),
    }
    return out
