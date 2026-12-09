"""The theorems called by AI and human authors: their debt (Fig. 3), overlap (Appendix E) and concentration (Appendix F).

Paper: Methods, Eqs. (used) and (residual). u is the median debt (or its residual on ln|P|u and ln|S|w with bin effects) of
the Mathlib theorems an AI main theorem's files or a project (only theorems entered by its version date) call. At equal
size, AI main theorems are drawn until the theorems their files call reach the number the projects call (DRAWS draws).
"""

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ctd import statistics
from ctd.analysis.data import AnalysisData

TOP_PERCENT = 1.0
FILE_CLASSES = ((2, 3), (4, 8), (9, None))  # theorems by the number of the projects' files that call them (Appendix E)


def unit_calls(data: AnalysisData, unit: str) -> NDArray[np.intp]:
    """The Mathlib theorems (rows of ``data.theorems``) that the files of an AI main theorem's closure call."""
    parts = [data.module_theorems[m] for m in data.openai_unit_modules[unit]]
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.intp)


def files_of(data: AnalysisData, units: list[str], drawn: list[int]) -> list[str]:
    """The files of the import closures of the drawn AI main theorems, each once, in the order of their names."""
    return sorted({m for i in drawn for m in data.openai_unit_modules[units[i]]})


def equal_size(data: AnalysisData) -> list[list[int]]:
    """For each subsample, the positions in ``sorted(data.openai["unit"])`` of its AI main theorems, in drawn order."""
    calls = [unit_calls(data, u) for u in sorted(data.openai["unit"])]
    target, generator, out = int(np.count_nonzero(data.theorems["y_projects"])), statistics.rng("equal_size"), []
    for _ in range(statistics.DRAWS):
        seen, reached, drawn = np.zeros(len(data.theorems), dtype=bool), 0, []
        for i in generator.permutation(len(calls)):
            new = calls[i][~seen[calls[i]]]
            seen[new], reached = True, reached + len(new)
            drawn.append(int(i))
            if reached >= target:
                break
        out.append(drawn)
    return out


def debt_residual(layer: NDArray[np.intp], y: NDArray[np.float64], *x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Residual of y on the columns x with fixed effects for the bins (Eq. residual)."""
    demean = lambda a: a - (np.bincount(layer, a) / np.bincount(layer))[layer]  # noqa: E731
    X = np.column_stack([demean(c) for c in x])
    return demean(y) - X @ np.linalg.lstsq(X, demean(y), rcond=None)[0]


def positions(data: AnalysisData, subsamples: list[list[int]]) -> dict[str, Any]:
    """Fig. 3: u of each AI main theorem and human project, the group medians and their difference."""
    t, units, pc = data.theorems, sorted(data.openai["unit"]), data.callers.projects
    delta, index = t["delta"].to_numpy(), pd.Index(t["name"])
    residual = debt_residual(pd.factorize(t["layer"], sort=True)[0], delta, t["lnpu"].to_numpy(), t["lnsw"].to_numpy())
    calls = {
        "openai": {u: unit_calls(data, u) for u in units},
        "human": {r: np.unique(index.get_indexer(pc.loc[pc["repo"] == r, "name"])) for r in data.projects},
    }
    calls = {g: {u: c for u, c in x.items() if len(c)} for g, x in calls.items()}  # the units that call a theorem
    measures = {"used": delta, "used_residual": residual}
    points = {m: {g: {u: statistics.median(v[c]) for u, c in x.items()} for g, x in calls.items()} for m, v in measures.items()}
    out: dict[str, Any] = {"mathlib_median": statistics.median(delta), "units": {g: len(x) for g, x in calls.items()}}
    for m, stream in (("used", "unconditional"), ("used_residual", "residual")):
        generator, value, draws = statistics.rng(f"positions/{stream}"), {}, {}
        for g in ("openai", "human"):
            v = np.array(list(points[m][g].values()))
            value[g] = statistics.median(v)
            replicates = (v[statistics.draw_blocks(generator, len(v))] for _ in range(statistics.REPLICATES))
            draws[g] = np.array([statistics.median(x) for x in replicates])
        value["difference"], draws["difference"] = value["openai"] - value["human"], draws["openai"] - draws["human"]
        out[m] = {k: {"value": value[k], "ci": statistics.interval(draws[k])} for k in value}
        a = points[m]["openai"]
        at_equal = [statistics.median(np.array([a[units[i]] for i in s if units[i] in a])) for s in subsamples]
        out[m]["equal_size"] = {"value": float(np.mean(at_equal)), "range": statistics.interval(at_equal)}
    return out | {"points": points}


def overlap(data: AnalysisData, subsamples: list[list[int]]) -> dict[str, Any]:
    """Appendices E and F: overlap with the projects' calls, its independence baseline, and concentration of calls."""
    n, units = len(data.theorems), sorted(data.openai["unit"])
    layer, layers = pd.factorize(data.theorems["layer"], sort=True)
    by_layer = lambda y: np.bincount(layer, y, len(layers)) / np.bincount(layer, minlength=len(layers))  # noqa: E731
    projects = data.callers.n_project.astype(float)
    y_project, shares, tops, rates = projects > 0, [], [], []
    for drawn in subsamples:
        calls = np.zeros(n)
        for m in files_of(data, units, drawn):
            calls[data.module_theorems[m]] += 1
        shares.append(((calls > 0) & y_project).sum() / y_project.sum())
        tops.append(statistics.top_share(calls, TOP_PERCENT))
        rates.append(by_layer(calls > 0))
    generator, project_rate, independent = statistics.rng("overlap/independence"), by_layer(y_project), []
    for i in range(statistics.GRAPHS):  # AI authors and projects call independently within bins, each at its own rate
        o, p = generator.random(n) < rates[i % len(rates)][layer], generator.random(n) < project_rate[layer]
        independent.append((o & p).sum() / max(p.sum(), 1))
    summary = lambda v: {"value": float(np.mean(v)), "range": statistics.interval(v)}  # noqa: E731
    top = {"openai": summary(tops), "projects": statistics.top_share(projects, TOP_PERCENT)}
    top["other_authors"] = statistics.top_share(data.callers.n_other, TOP_PERCENT)
    return {"overlap": summary(shares), "overlap_independent": summary(independent), "top_share": top}


def one_project_share(data: AnalysisData) -> list[dict[str, Any]]:
    """Appendix E: by number of calling files, the share of the projects' calls from the project with the most files."""
    files: dict[str, int] = {}
    top: dict[str, int] = {}
    for (name, _), n in Counter(zip(data.callers.projects["name"], data.callers.projects["repo"], strict=True)).items():
        files[name], top[name] = files.get(name, 0) + n, max(top.get(name, 0), n)
    f, t = np.array(list(files.values())), np.array([top[n] for n in files])
    classes = [(low, high, (f >= low) & (f <= (high or np.inf))) for low, high in FILE_CLASSES]
    return [{"files": [low, high], "theorems": int(k.sum()), "share": float(t[k].sum() / f[k].sum())} for low, high, k in classes]


def run(data: AnalysisData) -> dict[str, Any]:
    subsamples = equal_size(data)
    over = overlap(data, subsamples) | {"one_project_share": one_project_share(data)}
    return {"subsamples": subsamples, "positions": positions(data, subsamples), "overlap": over}
