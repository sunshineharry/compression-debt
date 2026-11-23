"""OpenAI's release at the size of the human projects: random subsamples of AI main theorems.

Paper: Methods, "Main theorems written and theorems called" (last sentence); used by Fig. 3 (``positions``) and by
Supplementary Appendices E and F (``overlap``, ``nulls/overlap``).

AI main theorems are drawn in random order, and the distinct Mathlib theorems that the files of their import closures call
are accumulated until they reach the number of distinct Mathlib theorems that the human projects call (each project only
the theorems that had entered Mathlib by its version date). The draw is repeated ``statistics.DRAWS`` times; every
analysis at equal size uses these same subsamples.
"""

from __future__ import annotations

import numpy as np

from ctd import statistics
from ctd.analysis.called.inputs import Inputs


def unit_calls(inputs: Inputs, unit: str) -> np.ndarray:
    """The Mathlib theorems (indices into ``inputs.theorems``) that the files of an AI main theorem's closure call."""
    parts = [inputs.module_theorems[m] for m in inputs.unit_modules[unit] if m in inputs.module_theorems]
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, int)


def draws(inputs: Inputs) -> list[list[int]]:
    """For each subsample, the indices into ``inputs.openai_units`` of its AI main theorems, in the order drawn."""
    calls = [unit_calls(inputs, u) for u in inputs.openai_units]
    target = int(inputs.theorems.y_projects.sum())
    generator = statistics.rng("equal size")
    out = []
    for _ in range(statistics.DRAWS):
        seen = np.zeros(len(inputs.theorems), bool)
        reached, drawn = 0, []
        for i in generator.permutation(len(calls)):
            drawn.append(int(i))
            new = calls[i][~seen[calls[i]]]
            seen[new] = True
            reached += len(new)
            if reached >= target:
                break
        out.append(drawn)
    return out
