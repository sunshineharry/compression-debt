"""Overlap in what OpenAI and the human projects call, and concentration of calls.

Paper: Supplementary Section "Overlap in what both sides call" and "Concentration of calls".

Theorems are those that entered Mathlib by the 25th percentile of the projects' version dates. OpenAI's calls are
compared at the size of the projects' calls: OpenAI main results are drawn in random order, their modules' calls
accumulated, until the distinct Mathlib names they write reach the number that the projects write. The statistic is the
share of the theorems that human projects call which OpenAI also calls. The independence baseline lets OpenAI and the
projects each call a theorem with their own call rate within the control layer.
"""

from __future__ import annotations

import numpy as np

from ctd.analysis.summary import top_share
from ctd.analysis.use.inputs import Inputs

SEED = 20261102
DRAWS = 200
BASELINE_DRAWS = 1000
TOP_PERCENT = 1.0  # share of the calls that fall on the most-called one percent of the theorems


def _summary(v) -> dict:
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "q025": float(np.quantile(v, 0.025)), "q975": float(np.quantile(v, 0.975))}


def draw_equal_size(inputs: Inputs, rng: np.random.Generator, subset_pos: np.ndarray, target: int, n_subset: int):
    """One OpenAI sample at the projects' size: calls per theorem of the subset, main results drawn, modules used."""
    seen = np.zeros(len(inputs.library_names), bool)
    used: set[str] = set()
    calls = np.zeros(n_subset)
    drawn = 0
    for unit in rng.permutation(inputs.openai_units):
        drawn += 1
        for m in inputs.unit_modules[unit]:
            if m in used:
                continue
            used.add(m)
            if m in inputs.module_names:
                seen[inputs.module_names[m]] = True
            if m in inputs.module_theorems:
                x = subset_pos[inputs.module_theorems[m]]
                calls[x[x >= 0]] += 1
        if seen.sum() >= target:
            break
    return calls, drawn, used


def run(inputs: Inputs) -> dict:
    t = inputs.theorems
    subset = np.nonzero((t.entry_day <= inputs.version_p25).values)[0]
    subset_pos = -np.ones(len(t), int)
    subset_pos[subset] = np.arange(len(subset))
    n = len(subset)
    layer = t.layer.iloc[subset].astype("category").cat.codes.values
    n_layers = int(layer.max()) + 1
    by_layer = lambda y: np.bincount(layer, y, n_layers) / np.bincount(layer, minlength=n_layers)  # noqa: E731
    projects = inputs.callers.n_project.values[subset].astype(float)
    others = inputs.callers.n_other.values[subset].astype(float)
    y_project, y_other = projects > 0, others > 0
    pc = inputs.callers.project_calls
    target = int(pc[pc.name.isin(inputs.library_names)].name.nunique())

    rng = np.random.default_rng(SEED)
    keys = ["called_share", "main_results", "jaccard", "share_of_project_calls", "top_share", "share_of_other_calls"]
    stats = {k: [] for k in keys}
    openai_rates = []
    for _ in range(DRAWS):
        calls, drawn, _ = draw_equal_size(inputs, rng, subset_pos, target, n)
        y = calls > 0
        stats["called_share"].append(y.mean())
        stats["main_results"].append(drawn)
        stats["jaccard"].append((y & y_project).sum() / max((y | y_project).sum(), 1))
        stats["share_of_project_calls"].append((y & y_project).sum() / max(y_project.sum(), 1))
        stats["top_share"].append(top_share(calls, TOP_PERCENT))
        stats["share_of_other_calls"].append((y & y_other).sum() / max(y_other.sum(), 1))
        openai_rates.append(by_layer(y))
    rng = np.random.default_rng(SEED)
    project_rate = by_layer(y_project)
    independent = []
    for i in range(BASELINE_DRAWS):
        o = rng.random(n) < openai_rates[i % DRAWS][layer]
        p = rng.random(n) < project_rate[layer]
        independent.append((o & p).sum() / max(p.sum(), 1))
    out = {
        "subset_theorems": n,
        "target_names": target,
        "openai_equal_size": {k: _summary(v) for k, v in stats.items()},
    }
    out["openai_equal_size"]["independent_share_of_project_calls"] = _summary(independent)
    out["projects"] = {"called_share": float(y_project.mean()), "top_share": top_share(projects, TOP_PERCENT)}
    out["other_authors"] = {"called_share": float(y_other.mean()), "top_share": top_share(others, TOP_PERCENT)}
    return out
