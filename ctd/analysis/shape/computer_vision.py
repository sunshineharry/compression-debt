"""Models from computer-vision papers placed in the same coordinates.

Paper: Discussion, "The same coordinates beyond mathematics"; Supplementary Fig. S8. The main model of a paper's code
is its statement (constructor) and proof (forward pass); the library is PyTorch and the widely used model libraries.
Papers before AI-assisted coding (CVPR 2018-2022, ICCV 2019 and 2021) and after it (CVPR 2025 and 2026, ICCV 2025) are
the two groups of the supplementary figure.
"""

from __future__ import annotations

import tomllib

import numpy as np

from ctd import tables
from ctd.analysis.coordinates import coordinates
from ctd.workdir import Workdir


def run(work: Workdir) -> dict:
    m = tables.read(tables.CV_MODELS, work.tables)
    c = coordinates(m.S_w, m.S_u, m.P_u, m.P_w)
    with open(work.records / "sources.toml", "rb") as handle:
        listed = tomllib.load(handle)["computer_vision_papers"]["conference"]
    group_of = {c["name"]: c["group"] for c in listed}
    group = np.array([group_of[f"{a} {b}"] for a, b in zip(m.conference, m.year, strict=True)])
    out = {"models": len(m)}
    for g in ("before", "between", "after"):
        k = group == g
        out[g] = {"models": int(k.sum()), **{col: float(c[col][k].median()) for col in ("C", "T", "D", "delta")}}
    return out
