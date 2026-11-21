"""Where each side writes and where it calls: written and used positions.

Paper: Methods, "Written and used positions", Eqs. (eq:used)-(eq:gap), (eq:resid); Results, Fig. 3 and Fig. 4f.

The used position of an OpenAI main result or a human project is the median debt of the Mathlib theorems it writes
(for a project, only theorems that had entered Mathlib by its version date); the residual used position is the median
of the debt residual after regressing debt on the two lengths with stratum fixed effects. The written position is the
debt of an OpenAI main result, or the weighted median over a project's main results. Intervals resample OpenAI main
results and human projects. The equal-size comparison draws OpenAI main results until the distinct theorems they call
reach the number a project calls.
"""

from __future__ import annotations

import numpy as np

from ctd.analysis.bootstrap import interval
from ctd.analysis.summary import weighted_quantile
from ctd.analysis.use.inputs import Inputs

SEED = 20261102
REPLICATES = 1000
EQUAL_SIZE_DRAWS = 200

_MEASURES = {
    "written": lambda t: t["written"],
    "written_self": lambda t: t["written0"],
    "used": lambda t: t["used"],
    "used_self": lambda t: t["used0"],
    "used_residual": lambda t: t["residual"],
    "gap": lambda t: t["written"] - t["used"],
    "gap_self": lambda t: t["written0"] - t["used"],
    "gap_self_z": lambda t: t["written0"] - t["used0"],
    "names": lambda t: t["n"].astype(float),
}


def debt_residual(layer: np.ndarray, y: np.ndarray, lnpu: np.ndarray, lnsw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residual of debt on ln|P|u and ln|S|w with stratum fixed effects, and the two coefficients."""
    demean = lambda a: a - (np.bincount(layer, a) / np.bincount(layer))[layer]  # noqa: E731
    X = np.stack([demean(lnpu), demean(lnsw)], 1)
    yy = demean(y)
    beta = np.linalg.lstsq(X, yy, rcond=None)[0]
    return yy - X @ beta, beta


def run(inputs: Inputs) -> dict:
    t = inputs.theorems
    layer = t.layer.astype("category").cat.codes.values
    delta, delta0 = t.delta.values, t.delta0.values
    resid, beta = debt_residual(layer, delta, t.lnpu.values, t.lnsw.values)
    out = {
        "mathlib": {
            "median_delta": float(np.median(delta)),
            "max_delta": float(delta.max()),
            "median_residual": float(np.median(resid)),
            "coefficient_ln_P_u": float(beta[0]),
        }
    }
    index = {n: i for i, n in enumerate(t.name)}
    entry = dict(zip(t.name, t.entry_day, strict=True))

    main = inputs.main
    openai_rows = main[main["sample"] == "A"].set_index("unit")
    human_rows = main[main["sample"] == "B"]
    units = inputs.openai_units
    calls_A = {
        u: np.unique(
            np.concatenate(
                [inputs.module_theorems[m] for m in inputs.unit_modules[u] if m in inputs.module_theorems] or [np.empty(0, int)]
            )
        )
        for u in units
    }
    written_B = {
        u: (
            weighted_quantile(g.delta.values, g.weight.values, 0.5),
            weighted_quantile(g.delta0.values, g.weight.values, 0.5),
        )
        for u, g in human_rows.groupby("unit")
    }
    pc = inputs.callers.project_calls
    calls_B = {}
    for u in inputs.projects:
        names = set(pc[pc.repo == u].name) & set(index)
        limit = inputs.versions.get(u, "")
        calls_B[u] = np.array(sorted(index[n] for n in names if limit and entry[n] <= limit), dtype=int)

    def table(keys, written, calls):
        return {
            "written": np.array([written(u)[0] for u in keys]),
            "written0": np.array([written(u)[1] for u in keys]),
            "used": np.array([np.median(delta[calls[u]]) for u in keys]),
            "used0": np.array([np.median(delta0[calls[u]]) for u in keys]),
            "residual": np.array([np.median(resid[calls[u]]) for u in keys]),
            "n": np.array([len(calls[u]) for u in keys]),
        }

    ka = [u for u in units if len(calls_A[u])]
    kb = [u for u in inputs.projects if len(calls_B[u])]
    TA = table(ka, lambda u: (openai_rows.delta[u], openai_rows.delta0[u]), calls_A)
    TB = table(kb, lambda u: written_B[u], calls_B)
    out["developments"] = {
        "openai": len(ka),
        "openai_without_names": len(units) - len(ka),
        "human": len(kb),
        "human_without_names": len(inputs.projects) - len(kb),
    }
    rng = np.random.default_rng(SEED)
    for name, fn in _MEASURES.items():
        va, vb = fn(TA), fn(TB)
        ba, bb = [], []
        for _ in range(REPLICATES):
            ba.append(np.median(va[rng.integers(len(va), size=len(va))]))
            bb.append(np.median(vb[rng.integers(len(vb), size=len(vb))]))
        ba, bb = np.array(ba), np.array(bb)
        out[name] = {
            "openai": {"value": float(np.median(va)), "ci": interval(ba)},
            "human": {"value": float(np.median(vb)), "ci": interval(bb)},
            "difference": {"value": float(np.median(va) - np.median(vb)), "ci": interval(ba - bb)},
        }

    sizes = np.array([len(calls_A[u]) for u in units])
    rng = np.random.default_rng(SEED)
    medians = []
    for _ in range(EQUAL_SIZE_DRAWS):
        r1, r2, r3 = [], [], []
        for u in kb:
            n = len(calls_B[u])
            candidates = np.nonzero(sizes >= n)[0]
            unit = units[int(rng.choice(candidates))] if len(candidates) else units[int(sizes.argmax())]
            modules = [m for m in inputs.unit_modules[unit] if m in inputs.module_theorems]
            seen: dict[int, int] = {}
            for j in rng.permutation(len(modules)):
                for x in rng.permutation(inputs.module_theorems[modules[j]]):
                    seen[int(x)] = 1
                    if len(seen) >= n:
                        break
                if len(seen) >= n:
                    break
            z = np.fromiter(seen, int)
            r1.append(np.median(delta[z]))
            r2.append(np.median(delta0[z]))
            r3.append(np.median(resid[z]))
        medians.append((np.median(r1), np.median(r2), np.median(r3)))
    m = np.array(medians)
    out["used_equal_size"] = {
        k: {"value": float(m[:, i].mean()), "ci": interval(m[:, i])} for i, k in enumerate(["delta", "delta0", "residual"])
    }
    out["above_mathlib_max"] = _above_max(openai_rows, written_B, kb, ka, delta.max())
    return out


def _above_max(openai_rows, written_B, kb, ka, top) -> dict:
    """Share of OpenAI main results and of human projects that write more debt than any Mathlib theorem."""
    wa = openai_rows.delta.loc[ka].values
    wb = np.array([written_B[u][0] for u in kb])
    return {"openai_percent": float(100 * np.mean(wa > top)), "human_percent": float(100 * np.mean(wb > top))}
