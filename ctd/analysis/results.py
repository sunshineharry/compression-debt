"""Run the whole analysis and write the numbers of the paper.

Writes to ``<work>/results/``: ``results.json`` (every number of the paper, grouped by the part of the paper it belongs
to), ``table_samples.tsv`` (Table 2) and ``table_robustness.tsv`` (Table S1).
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from ctd.analysis.comparison import SAMPLES
from ctd.analysis.shape import computer_vision, displacement, examples
from ctd.analysis.shape import null as shape_null
from ctd.analysis.shape import samples as sample_table
from ctd.analysis.use import acyclic, capacity, inputs, null_order, null_overlap, odds, overlap, positions
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

READINGS = {
    "baseline": "Baseline",
    "alternative_unfolding": "Alternative unfolding",
    "recent_lean": "Recent versions of Lean only",
    "whole_project": "Written length over the whole project",
}


def _cell(x: dict) -> str:
    return f"{x['point']:+.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"


def robustness_table(shape: dict) -> pd.DataFrame:
    rows = []
    for key, label in READINGS.items():
        row = {"definition": label}
        for s in SAMPLES:
            row[s] = _cell(shape[s][key]["delta"])
        rows.append(row)
    rows.append({"definition": "Projects", **{s: str(shape[s]["baseline"]["n"]["B"]) for s in SAMPLES}})
    return pd.DataFrame(rows)


def run(work: Workdir, graphs: int = null_order.GRAPHS) -> dict:
    """Run the analysis; ``graphs`` random graphs per null model (0 skips the null models)."""
    work.results.mkdir(parents=True, exist_ok=True)
    out: dict = {}
    census = pd.read_csv(work.records / "census.tsv", sep="\t", dtype=str, keep_default_na=False)
    out["census_projects"] = {s: int((census["sample"] == s).sum()) for s in SAMPLES}  # projects entering at each sample
    out["shape_displacement"] = {s: displacement.run(work, s) for s in SAMPLES}
    out["examples"] = examples.run(work)
    if graphs:
        out["shape_null"] = shape_null.run(work, graphs)
    out["computer_vision"] = computer_vision.run(work)
    table = sample_table.table(work)
    table.to_csv(work.results / "table_samples.tsv", sep="\t", index=False)
    robustness_table(out["shape_displacement"]).to_csv(work.results / "table_robustness.tsv", sep="\t", index=False)
    logger.info("shape branch done")

    data = inputs.load(work)
    y_projects = data.theorems.name.isin(odds.called_by_projects(data.theorems, data.callers.project_calls, data.versions))
    out["use"] = {
        "mathlib_theorems": len(data.theorems),
        "version_p25": data.version_p25,
        "odds": odds.run(data.theorems, data.callers.n_other > 0, data.callers.n_openai > 0, y_projects, data.version_p25),
        "positions": positions.run(data),
        "overlap": overlap.run(data),
        "capacity": capacity.run(work),
        "cycles": acyclic.components(work),
    }
    if graphs:
        out["use"]["null_order"] = null_order.run(work, data, graphs)
        out["use"]["null_overlap"] = null_overlap.run(data, graphs)
    out["parameters"] = {
        "bootstrap_shape": displacement.REPLICATES,
        "bootstrap_use": odds.REPLICATES,
        "random_graphs": graphs,
        "top_percent": overlap.TOP_PERCENT,
    }
    with open(work.results / "results.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    logger.info("wrote %s", work.results / "results.json")
    return out
