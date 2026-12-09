"""The main theorems written by AI and human authors (Methods, Eq. (displacement); Results; Fig. 4; Appendices G, H).

Bins: field group x third of |S|w, a field's three bins merged when any holds fewer than three main theorems of either
sample. Ratios: weighted least squares of ln|P|w on an AI indicator, field effects and the lengths held fixed; matching
within a factor e^0.5 of unfolded proof length. Intervals resample AI main theorems (or papers) and projects, one named
stream per statistic; a subset of a project's main theorems keeps the project's weight of one.
"""

from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ctd import records, statistics, tables
from ctd.analysis import metrics
from ctd.analysis.data import AnalysisData, in_closure, stack
from ctd.statistics import median, weighted_median

DISPLACED = ("delta", "D", "T")  # the coordinates whose displacement the paper reports
SHORT_STATEMENT = 5  # statements of five tokens or fewer: OpenAI's release often states a theorem through its definitions
MIN_RESULTS = 3
RECENT_LEAN_MINOR = 27  # Table S4, "Recent versions of Lean only": toolchain v4.27 or later
MATCH = 0.5  # largest difference in ln|P|u of a matched pair
HELD_FIXED = {  # Table S5: the lengths held fixed in each regression (P_u_floor = max(|P|u, |P|w), as in T)
    "written_statement": ("S_w",), "statement_with_definitions": ("S_w_def",), "unfolded_statement": ("S_u",),
    "written_and_unfolded_statement": ("S_w", "S_u"), "unfolded_statement_and_proof": ("S_u", "P_u_floor"),
    "all_three": ("S_w", "S_u", "P_u_floor"),
}
SAME_MATHEMATICS = "unfolded_statement_and_proof"  # the regression of "roughly 7 times" (Results, Fig. 4(d))
CROUZEIX_NAMES = ("OAI.DirectCrouzeix.complete_crouzeix", "OAI.CompleteCrouzeix.main")  # one inequality, two papers
Floats = NDArray[np.float64]


def thirds(reference: ArrayLike) -> Floats:
    """The cuts between the thirds of a length over both samples together."""
    return np.quantile(np.asarray(reference, dtype=float), [1 / 3, 2 / 3])


def third_of(cuts: Floats, length: ArrayLike) -> NDArray[np.intp]:
    return np.searchsorted(cuts, length, side="right")


def assign_strata(t: pd.DataFrame, length: str = "S_w") -> pd.DataFrame:
    third = third_of(thirds(t[length]), t[length])
    counts = Counter(zip(t["field"], third.tolist(), t["sample"], strict=True))
    sparse = [f for f in set(t["field"]) if any(counts[f, k, s] < MIN_RESULTS for k in (0, 1, 2) for s in ("A", "B"))]
    stratum = np.where(t["field"].isin(sparse), t["field"] + "|all", t["field"] + "|" + third.astype(str))
    return t.assign(third=third, stratum=stratum)


def reweighted(human: pd.DataFrame) -> pd.DataFrame:
    """A subset of the human main theorems with each remaining project's weight back at one."""
    return human.assign(weight=statistics.renormalize_weights(human["unit"].to_numpy(), human["weight"]))


def replicates(blocks: NDArray[Any], name: str, groups: tuple[NDArray[np.bool_], ...] = ()) -> Iterator[Floats]:
    """Row multiplicities of the replicates of stream ``name`` drawing whole ``blocks``, separately in each of ``groups``."""
    groups = groups or (np.ones(len(blocks), dtype=bool),)
    codes, generator = [(g, *pd.factorize(blocks[g], sort=True)) for g in groups], statistics.rng(name)
    for _ in range(statistics.REPLICATES):
        m = np.empty(len(blocks))
        for g, code, uniques in codes:
            m[g] = statistics.block_weights(generator, code.astype(np.intp), len(uniques))
        yield m


def _bootstrap(t: pd.DataFrame, statistic: Callable[[Floats], Any], name: str, unit: str = "unit") -> list[Any]:
    """``statistic`` of each replicate that draws AI units and human projects with replacement."""
    a = (t["sample"] == "A").to_numpy()
    return [statistic(m) for m in replicates(t[unit].to_numpy(), name, (a, ~a))]


def displacement(t: pd.DataFrame) -> Callable[[Floats], dict[str, float]]:
    """Eq. (displacement) of DISPLACED as a function of the row weights."""
    a = (t["sample"] == "A").to_numpy()
    cells = [(idx[a[idx]], idx[~a[idx]]) for idx in t.groupby("stratum").indices.values()]
    x = {c: t[c].to_numpy(dtype=float) for c in DISPLACED}

    def at(w: Floats) -> dict[str, float]:
        total, norm = dict.fromkeys(DISPLACED, 0.0), 0.0
        for ia, ib in cells:
            if (share := w[ia].sum()) > 0 and w[ib].sum() > 0:
                norm += share
                for c in DISPLACED:
                    total[c] += share * (weighted_median(x[c][ia], w[ia]) - weighted_median(x[c][ib], w[ib]))
        return {c: v / norm if norm else float("nan") for c, v in total.items()}

    return at


def table_s4(data: AnalysisData, sample: str) -> dict[str, Any]:
    """Table S4 for one human sample: the baseline and six alternatives, each with its own random stream."""
    openai, human = data.openai, data.human[sample]
    recent = reweighted(tables.rows(human, human["toolchain"].str.extract(r"v4\.(\d+)")[0].astype(float) >= RECENT_LEAN_MINOR))
    short = (tables.rows(openai, openai["S_w"] > SHORT_STATEMENT), reweighted(tables.rows(human, human["S_w"] > SHORT_STATEMENT)))
    base = assign_strata(stack(openai, human))
    stmt_defs = assign_strata(stack(openai, human, written="P_w_def", statement="S_w_def"), "S_w_def")
    frames = {"baseline": base, "alternative_unfolding": assign_strata(stack(openai, human, marginal=True))}
    frames |= {"recent_lean": assign_strata(stack(openai, recent)),
               "whole_project": assign_strata(stack(openai, human, "P_w_all"))}
    frames |= {"short_statements_removed": assign_strata(stack(*short)), "statement_definitions": stmt_defs}
    frames |= {"bins_unfolded_statement": assign_strata(base, "S_u"), "papers_resampled": base}
    out: dict[str, Any] = {}
    for name, t in frames.items():
        unit, weight, at = "paper" if name == "papers_resampled" else "unit", t["weight"].to_numpy(dtype=float), displacement(t)
        point, draws = at(weight), _bootstrap(t, lambda m, f=at, w=weight: f(w * m), f"displacement/{sample}/{name}", unit)
        out[name] = {c: {"value": point[c], "ci": statistics.interval([d[c] for d in draws], label=name)} for c in DISPLACED}
        out[name]["n"] = {s: len(set(t.loc[t["sample"] == s, unit])) for s in ("A", "B")}
    return out


def _regression(t: pd.DataFrame, columns: tuple[str, ...], response: str = "W") -> Callable[[Floats], float]:
    """The ratio exp(b) of the indicator of AI authors as a function of the row weights."""
    a = (t["sample"] == "A").to_numpy()
    X = np.column_stack([a, *(metrics.log_length(t[c]) for c in columns), pd.get_dummies(t["field"]).to_numpy()]).astype(float)
    y = metrics.log_length(t[response])

    def at(w: Floats) -> float:
        root = np.sqrt(np.where(a, w / w[a].sum(), w / w[~a].sum()))
        return float(np.exp(np.linalg.lstsq(X * root[:, None], y * root, rcond=None)[0][0]))

    return at


def _matching(t: pd.DataFrame) -> Callable[[Floats], tuple[float, int]]:
    """exp(mean over matched AI main theorems of ln|P|w minus the matched projects' weighted median) of multiplicities."""
    a = (t["sample"] == "A").to_numpy()
    proof, written = metrics.log_length(t["P_u_floor"]), metrics.log_length(t["W"])
    h_unit, h_weight = t["unit"].to_numpy()[~a], t["weight"].to_numpy(dtype=float)[~a]
    windows = []
    for i in np.nonzero(a)[0]:
        if (match := np.abs(proof[~a] - proof[i]) < MATCH).any():
            windows.append((i, match, statistics.renormalize_weights(h_unit[match], h_weight[match])))

    def ratio(mult: Floats) -> tuple[float, int]:
        gaps, times = [], []
        for i, match, base in windows:
            if mult[i] > 0 and (w := base * mult[~a][match]).sum() > 0:
                gaps.append(written[i] - weighted_median(written[~a][match], w))
                times.append(mult[i])
        return (float(np.exp(np.average(gaps, weights=times))), len(gaps)) if gaps else (float("nan"), 0)

    return ratio


def table_s5(main: pd.DataFrame) -> dict[str, Any]:
    """Table S5 and the matching of Appendix H on the primary sample."""
    t = main.assign(P_u_floor=np.maximum(main["P_u"].astype(float), main["W"]))
    weight, out = t["weight"].to_numpy(dtype=float), {}
    for key, columns in HELD_FIXED.items():
        at = _regression(t, columns, "P_w_def" if key == "statement_with_definitions" else "W")
        out[key] = {"value": at(weight), "ci": statistics.interval(_bootstrap(t, lambda m, f=at: f(weight * m), f"ratio/{key}"))}
    ratio = _matching(t)
    (value, matched), draws = ratio(np.ones(len(t))), _bootstrap(t, lambda m: ratio(m)[0], "ratio/matching")
    return out | {"matching": {"value": value, "matched": matched, "ci": statistics.interval(draws)}}


def lengths(data: AnalysisData, main: pd.DataFrame) -> dict[str, Any]:
    """Where the written proof length lies: bare proof, supporting lemmas, whole projects (Results, Fig. 4(c), (e))."""
    a, h, m = tables.rows(main, main["sample"] == "A"), tables.rows(main, main["sample"] == "B"), data.theorems
    hw, cuts = h["weight"].to_numpy(dtype=float), thirds(main["S_w"])
    m_third, whole = third_of(cuts, m["S_w"]), h.groupby("unit")["P_w_all"].first()
    bare = {"A_bare": median(a["P_b"]), "B_bare": weighted_median(h["P_b"], hw)}
    supporting = {"A_supporting": median(a["W"] - a["P_b"]), "B_supporting": weighted_median(h["W"] - h["P_b"], hw)}
    r = data.results
    groups = {"openai": r["library"] == "openai", "human": r["library"].isin(data.projects), "mathlib": r["library"] == "mathlib"}
    groups = {g: tables.rows(r, x) for g, x in groups.items()}
    theorem = {g: tables.rows(x, x["kind"] == tables.THEOREM_KIND) for g, x in groups.items()}
    helpers = {g: int(x["n_helpers"].to_numpy().sum()) for g, x in groups.items()}  # every merged helper is a theorem
    return {
        "short_statements": {  # a human project counts once
            "A": float(np.mean(a["S_w"] <= SHORT_STATEMENT)),
            "B": float(hw[(h["S_w"] <= SHORT_STATEMENT).to_numpy()].sum() / hw.sum()),
        },
        "written_proof_by_third": {
            "cuts": cuts.tolist(),
            "mathlib": [median(m["P_w"][m_third == k]) for k in range(3)],
            "B": [weighted_median(h["W"][h["third"] == k], hw[h["third"] == k]) for k in range(3)],
            "A": [median(a["W"][a["third"] == k]) for k in range(3)],
        },
        "bare_and_supporting": bare | supporting,
        "supporting_lemmas_ratio": supporting["A_supporting"] / supporting["B_supporting"],
        "supporting_declarations_median": median(a["n_reached"]),
        "longer_than_median_project": float(np.mean(median(whole) < a["W"])),  # than the written length of the median project
        "crouzeix": {n: float(w) for n, w in zip(a["name"], a["W"], strict=True) if n in CROUZEIX_NAMES},
        "mathlib_reaching_median_debt": {  # Mathlib theorems with at least the median debt of each sample (Table S3)
            s: int(np.count_nonzero(m["delta"] >= weighted_median(g["delta"], g["weight"]))) for s, g in (("A", a), ("B", h))
        },
        "theorem_proof_median": {g: median(x["P_b"].dropna()) for g, x in theorem.items()},
        "helper_share": {g: helpers[g] / (len(theorem[g]) + helpers[g]) for g in groups},
    }


def _statement_definitions_summary(frame: pd.DataFrame, weights: Floats) -> dict[str, float]:
    s_w, s_def = frame["S_w"].to_numpy(dtype=float), frame["S_w_def"].to_numpy(dtype=float)
    p_w, p_def = frame["P_w"].to_numpy(dtype=float), frame["P_w_def"].to_numpy(dtype=float)
    n_def = frame["n_statement_defs"].to_numpy(dtype=float)
    d = metrics.log_length(p_w) - metrics.log_length(s_w)
    d_def = metrics.log_length(p_def) - metrics.log_length(s_def)
    return {
        "statement_uses_definitions": float(weights[n_def > 0].sum() / weights.sum()),
        "definitions_median": weighted_median(n_def, weights),
        "statement_median": weighted_median(s_w, weights),
        "statement_with_definitions_median": weighted_median(s_def, weights),
        "proof_with_definitions_deducted_median": weighted_median(p_def, weights),
        "D_median": weighted_median(d, weights),
        "D_with_definitions_median": weighted_median(d_def, weights),
    }


def support(data: AnalysisData) -> dict[str, Any]:
    """Appendix H: supporting declarations R(i) and own-development statement definitions for AI and human main theorems."""
    graph, a, h = data.openai_graph, data.openai, data.human["primary"]
    supporters: dict[str, list[str]] = {}
    rows = []
    for name, paper, s_w, written, s_def in zip(a["name"], a["paper"], a["S_w"], a["P_w"], a["S_w_def"], strict=True):
        within = in_closure(data.openai_modules, data.openai_closure[name])
        reached = metrics.supporting(graph, name, within)
        for v in reached:
            supporters.setdefault(v, []).append(paper)
        definitions = metrics.statement_definitions(graph, name, within)
        recomputed = graph.p_tok[graph.rows([name])[0]] + graph.tokens(reached)
        rows.append((recomputed == written) and (s_w + graph.tokens(definitions) == s_def))
    out: dict[str, Any] = {
        "theorems": len(rows),
        "recomputed_equal": int(np.count_nonzero(rows)),
        "supporting_declarations": len(supporters),
        "support_one_main_theorem": float(np.mean([len(p) == 1 for p in supporters.values()])),
        "support_one_paper": float(np.mean([len(set(p)) == 1 for p in supporters.values()])),
    }
    out |= _statement_definitions_summary(a, np.ones(len(a), dtype=float))
    out["human"] = _statement_definitions_summary(h, h["weight"].to_numpy(dtype=float))
    return out


def run(data: AnalysisData) -> dict[str, Any]:
    shape = {s: table_s4(data, s) for s in records.SAMPLES}
    main = assign_strata(stack(data.openai, data.human["primary"]))
    exp = lambda x: {"value": float(np.exp(x["value"])), "ci": np.exp(x["ci"]).tolist()}  # noqa: E731
    ratios = {
        "same_field_and_third": "baseline",
        "short_statements_removed": "short_statements_removed",
        "statement_definitions": "statement_definitions",
    }
    out = {"table_s4": shape, "table_s5": table_s5(main), "lengths": lengths(data, main), "support": support(data)}
    return out | {"written_proof_ratio": {k: exp(shape["primary"][s]["D"]) for k, s in ratios.items()}}  # e^{Delta D}
