"""Overlap in what OpenAI and the human projects call, and concentration of calls.

Paper: Supplementary Appendices E (overlap in the theorems called) and F (concentration of calls).

The theorems are all Mathlib theorems, as in Fig. 3 (a project calls only those that had entered Mathlib by its version
date). OpenAI's calls are taken at the size of the projects' calls, on the subsamples of ``equal_size``: the files of the
subsample's import closures, each counted once.
Overlap: the share of the theorems that the human projects call which the subsample also calls. Concentration: the share
of the calls, counted in calling files, that go to the most-called 1% of the theorems. Both are averaged over the
subsamples, with the range of the central 95% of them. The independence baseline lets OpenAI and the projects each call
a theorem with their own call rate within its bin of field and entry period.
"""

from __future__ import annotations

import numpy as np

from ctd import statistics
from ctd.analysis.called.inputs import Inputs
from ctd.statistics import top_share

TOP_PERCENT = 1.0
FILE_CLASSES = ((2, 3), (4, 8), (9, None))  # theorems by the number of the projects' files that call them (Appendix E)


def _summary(v) -> dict:
    v = np.asarray(v, dtype=float)
    return {"value": float(v.mean()), "range": statistics.interval(v)}


def scope_positions(inputs: Inputs) -> tuple[np.ndarray, np.ndarray]:
    """Indices (into ``inputs.theorems``) of the theorems compared, all of them, and each theorem's position among them."""
    scope = np.arange(len(inputs.theorems))
    return scope, scope.copy()


def files_of(inputs: Inputs, drawn: list[int]) -> list[str]:
    """The files (modules) of the import closures of the drawn AI main theorems, each once, in the order of their names."""
    return sorted({m for i in drawn for m in inputs.unit_modules[inputs.openai_units[i]] if m in inputs.module_theorems})


def run(inputs: Inputs, subsamples: list[list[int]]) -> dict:
    scope, position = scope_positions(inputs)
    n = len(scope)
    layer = inputs.theorems.layer.values[scope]
    codes = {x: i for i, x in enumerate(sorted(set(layer)))}
    layer = np.array([codes[x] for x in layer])
    by_layer = lambda y: np.bincount(layer, y, len(codes)) / np.bincount(layer, minlength=len(codes))  # noqa: E731
    projects = inputs.callers.n_project.values[scope].astype(float)
    others = inputs.callers.n_other.values[scope].astype(float)
    y_project = projects > 0

    stats: dict[str, list] = {"overlap": [], "top_share": []}
    openai_rates = []
    for drawn in subsamples:
        calls = np.zeros(n)
        for m in files_of(inputs, drawn):
            x = position[inputs.module_theorems[m]]
            calls[x[x >= 0]] += 1
        y = calls > 0
        stats["overlap"].append((y & y_project).sum() / y_project.sum())
        stats["top_share"].append(top_share(calls, TOP_PERCENT))
        openai_rates.append(by_layer(y))
    generator = statistics.rng("overlap/independence")
    project_rate = by_layer(y_project)
    independent = []
    for i in range(statistics.GRAPHS):
        o = generator.random(n) < openai_rates[i % len(openai_rates)][layer]
        p = generator.random(n) < project_rate[layer]
        independent.append((o & p).sum() / max(p.sum(), 1))
    return {
        "theorems": n,
        "overlap": _summary(stats["overlap"]),
        "overlap_independent": _summary(independent),
        "top_share": {
            "openai": _summary(stats["top_share"]),
            "projects": top_share(projects, TOP_PERCENT),
            "other_authors": top_share(others, TOP_PERCENT),
        },
        "one_project_share": one_project_share(inputs, position),
    }


def one_project_share(inputs: Inputs, position: np.ndarray) -> list[dict]:
    """Appendix E: for the theorems that the projects' files call, by the number of calling files, the share of these
    calls that come from the one project with the most calling files."""
    index = {name: i for i, name in enumerate(inputs.theorems.name)}
    pc = inputs.callers.project_calls
    pc = pc[pc.name.isin(index)]
    pc = pc.assign(p=position[pc.name.map(index).values])
    pc = pc[pc.p >= 0].drop_duplicates(["repo", "module", "p"])
    per_project = pc.groupby(["p", "repo"]).size()
    files = per_project.groupby("p").sum()
    top = per_project.groupby("p").max()
    out = []
    for low, high in FILE_CLASSES:
        k = (files >= low) & ((files <= high) if high else True)
        out.append({"files": [low, high], "theorems": int(k.sum()), "share": float(top[k].sum() / files[k].sum())})
    return out
