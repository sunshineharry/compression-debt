"""Run the analysis and write the paper's numbers into ``<work>/results/``.

The tables of the paper as TSV, as printed (Table 1, Supplementary Tables S1 to S6); ``results.json`` with every other
number the paper reports, grouped as the paper is; the points of Fig. 3 and Fig. 5(a). The analysis modules compute every
quantity; this module only selects, rounds (once, to the digits the paper prints) and writes.
"""

import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from ctd import statistics
from ctd.analysis import capacity, describe
from ctd.analysis.called import association, nulls
from ctd.analysis.called import comparison as calls
from ctd.analysis.data import load
from ctd.analysis.written import comparison as written
from ctd.analysis.written import revisions
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

TABLE_S2 = {  # rows in the printed order, with their printed labels
    "baseline": "Baseline", "role": "Role of the theorem also fixed", "no_simp": "Simplification lemmas removed",
    "unchanged": "Theorems unchanged since entry", "all_entry_dates": "All entry dates outside the porting period",
    "directory": "Bins by Mathlib directory and period",
    "bare_proof": "Bare proof length only", "supporting_only": "Bare proof length also fixed",
    "last_edit": "Supporting lemmas from the last edit",
}
TABLE_S4 = {
    "baseline": "Baseline", "alternative_unfolding": "Alternative unfolding", "recent_lean": "Recent versions of Lean only",
    "whole_project": "Written length over the whole project",
    "papers_resampled": "AI main theorems of one paper resampled together",
    "short_statements_removed": "Statements of five tokens or fewer removed",
    "statement_definitions": "Statements with definitions of the development",
    "bins_unfolded_statement": "Bins by unfolded statement length",
}
TABLE_S5 = {
    "written_statement": "Written statement length",
    "statement_with_definitions": "Written statement length with definitions of the development",
    "unfolded_statement": "Unfolded statement length",
    "written_and_unfolded_statement": "Written and unfolded statement length",
    "unfolded_statement_and_proof": "Unfolded statement length and unfolded proof length", "all_three": "All three lengths",
}


def r(x: Any, digits: int = 2) -> float | int | None:
    """A number as the paper prints it: ``digits`` decimals (an integer for 0 or fewer); None for a missing one."""
    if x is None or not np.isfinite(x):
        return None
    value = round(float(x), digits) + 0.0  # no negative zero
    return int(value) if digits <= 0 else value


def ci(x: dict[str, Any], digits: int = 2, scale: float = 1.0) -> dict[str, Any]:
    """A value with its interval (``ci``) or its range over subsamples or graphs (``range``)."""
    val = None if x["value"] is None else r(x["value"] * scale, digits)
    return {"value": val} | {k: [None if v is None else r(v * scale, digits) for v in x[k]] for k in ("ci", "range") if k in x}


def each(x: dict[str, Any], digits: int = 0, scale: float = 1.0) -> dict[str, Any]:
    return {k: None if v is None else r(scale * v, digits) for k, v in x.items()}


def fixed(x: Any, digits: int = 2, sign: bool = False) -> str:
    """A number as a table prints it, with trailing zeros."""
    v = r(x, digits)
    return "" if v is None else f"{v:{'+' if sign else ''}.{digits}f}"


def cell(x: dict[str, Any], digits: int = 2, sign: bool = False) -> str:
    return f"{fixed(x['value'], digits, sign)} [{fixed(x['ci'][0], digits)}, {fixed(x['ci'][1], digits)}]"


def _tables(work: Workdir, *parts: dict[str, Any]) -> None:
    def write(rows: Any, name: str) -> None:
        pd.DataFrame(rows).to_csv(work.results / name, sep="\t", index=False)

    d, a, w, rv, c = parts
    mvt, s2, s4, points = d["examples"]["mean_value_theorem"], a["table_s2"], w["table_s4"], c["positions"]["points"]
    lengths = {k: mvt[k] for k in ("S_w", "S_u", "P_w", "P_b", "lemma_written_for_it", "P_u")}
    write([lengths | {k: fixed(mvt[k]) for k in ("C", "T", "D", "delta")}], "table_1_mean_value_theorem.tsv")
    corners = d["examples"]["corners"]
    write([{"theorem": n} | {k: fixed(v, 1) for k, v in x.items()} for n, x in corners.items()], "table_s1_corners.tsv")
    odds = {k: s2[k]["odds_ratio_per_doubling"] for k in TABLE_S2}
    s2_rows = [{"specification": t, "theorems": s2[k]["theorems"]} | {g: cell(x[g]) if g in x else "" for g in odds["baseline"]}
               for k, t in TABLE_S2.items() for x in [odds[k]]]
    write(s2_rows, "table_s2_association.tsv")
    medians = ["D", "T", "delta", "delta_q1", "delta_q3"]
    s3 = pd.DataFrame([x | {k: r(x[k], 0) for k in ("S_w", "P_w")} | {k: fixed(x[k]) for k in medians}
                       for x in d["samples_table"]])
    write(s3.astype({"projects": "Int64"}), "table_s3_samples.tsv")
    s4_rows = [{"definition": label} | {s: cell(s4[s][k]["delta"], sign=True) for s in s4} for k, label in TABLE_S4.items()]
    for label, k in (("Projects", "baseline"), ("Projects on recent versions of Lean", "recent_lean")):
        s4_rows.append({"definition": label} | {s: str(s4[s][k]["n"]["B"]) for s in s4})
    write(s4_rows, "table_s4_displacement.tsv")
    write([{"lengths held fixed": t, "ratio": cell(w["table_s5"][k], 1)} for k, t in TABLE_S5.items()], "table_s5_ratio.tsv")
    write(d["census_table"], "table_s6_census.tsv")
    fig3 = [{"group": g, "unit": u, "median_debt": r(v), "median_residual": r(points["used_residual"][g][u])}
            for g in ("openai", "human") for u, v in points["used"][g].items()]
    write(fig3, "fig3_points.tsv")
    write({k: [r(x, 0) for x in v] for k, v in rv["review"]["points"].items()}, "fig5a_points.tsv")


def _samples(s: dict[str, Any]) -> dict[str, Any]:
    first = {"first_round_projects": s["first_round_projects"], "first_pass_recall_percent": r(100 * s["first_pass_recall"], 1)}
    ai = {"repositories_with_ai_commit": s["repositories_with_ai_commit"],
          "earliest_ai_commit_month": s["earliest_ai_commit"][:7]}
    rest = ("earliest_ai_commit_false_positives", "created_before_cutoff", "later_with_professional_lead")
    return {"census": first | ai | {k: s[k] for k in rest}}


def _coordinates(examples: dict[str, Any], correlations: dict[str, dict[str, float]]) -> dict[str, Any]:
    c, f = examples["circulant_hadamard"], examples["fermat"]
    return {
        "circulant_hadamard": {"S_w": c["S_w"], "P_w": c["P_w"], "delta": r(c["delta"])}
        | {"P_w_times_mean_value_theorem": r(c["P_w_times_mean_value_theorem"], 0)},
        "fermat_last_theorem": {"S_w": f["S_w"], "P_w_exponent_3": f["n3_P_w"], "P_w_exponent_0": f["n0_P_w"]}
        | {"D_exponent_3": r(f["n3_D"], 1), "D_exponent_0": r(f["n0_D"], 1), "D_difference": r(f["D_difference"], 1)},
        "correlations": {k: each(x, 2) for k, x in correlations.items()},
    }


def _null_calls(nc: dict[str, Any]) -> dict[str, Any]:
    odds: dict[str, Any] = {"odds_ratio_mean": {g: r(x["null_mean"]) for g, x in nc["adjusted"].items()}}
    odds["odds_ratio_range"] = {g: [r(v) for v in x["null_range"]] for g, x in nc["adjusted"].items()}
    p = {f"order/{m}": {g: r(x["p_below_null"], 3) for g, x in nc[m].items()} for m in ("adjusted", "unadjusted")}
    return {"graphs": nc["graphs"]} | odds | {"p": p}


def _called(cutoff: str, a: dict[str, Any], c: dict[str, Any], n: dict[str, Any]) -> dict[str, Any]:
    pos, ov, scc = c["positions"], c["overlap"], n["components"]
    one_project = [{"files": x["files"], "share": r(100 * x["share"], 0)} for x in ov["one_project_share"]]
    top = ov["top_share"]
    used, residual = pos["used"], pos["used_residual"]
    out: dict[str, Any] = {
        "entered_by": cutoff,
        "odds_lower_per_doubling_percent": each(a["odds_lower_per_doubling"], 0, 100),
        "ratio_of_odds_ratios": {k: ci(v) for k, v in a["ratio_of_odds_ratios"].items()},
        "percentile_of_debt": {g: {k: ci(v, 1) for k, v in x.items()} for g, x in a["percentile_median"].items()},  # Fig. 2(a)
        "share_called_by_debt_bin": {g: [ci(v) for v in x] for g, x in a["share_by_debt_bin"].items()},  # Fig. S3(a)
        "slope_by_unfolded_proof_bin": {g: [ci(v, 3) for v in x] for g, x in a["slope_by_unfolded_bin"].items()},  # Fig. S3(b)
        "slopes_above_shortest_fifth": a["slopes_above_shortest_fifth"],
        "role_shares_percent": each(a["role_shares"], 0, 100),
        "strongly_connected_components": {"components": scc["components"], "declarations": scc["in_components"]}
        | {"share_percent": r(100 * scc["share"])},
        "debt_of_theorems_called": {k: ci(used[k]) for k in ("openai", "human", "difference")}  # Fig. 3
        | {"mathlib_median": r(pos["mathlib_median"]), "openai_at_equal_size": ci(used["equal_size"])}
        | {"residual": {k: ci(residual[k]) for k in ("openai", "human", "difference")}, "units": pos["units"]},
        "overlap_percent": {"observed": ci(ov["overlap"], 1, 100), "independent": r(100 * ov["overlap_independent"]["value"], 1)}
        | {"one_project_share_by_calling_files": one_project},
        "calls_to_top_one_percent_percent": {"openai": ci(top["openai"], 1, 100)}  # Appendix F
        | {"human": r(100 * top["projects"], 1), "mathlib_contributors": r(100 * top["other_authors"], 1)},
    }
    if "overlap" in n:  # Appendix E, Fig. S4
        out["overlap_percent"] |= {v: ci(n["overlap"][v], 1, 100) for v in ("curveball", "erdos_renyi")}
    if "calls" in n:  # Appendix C, Fig. 2(b)
        nc = n["calls"]
        out["null_model_of_calls"] = _null_calls(nc) | {"within_directory": _null_calls(nc["within_directory"])}
    return out


def _statement_defs(x: dict[str, Any]) -> dict[str, Any]:
    counts = (
        "definitions_median", "statement_median", "statement_with_definitions_median", "proof_with_definitions_deducted_median"
    )
    return (
        {"statement_uses_definitions_percent": r(100 * x["statement_uses_definitions"], 0)}
        | each({k: x[k] for k in counts})
        | each({k: x[k] for k in ("D_median", "D_with_definitions_median")}, 2)
    )


def _written(w: dict[str, Any], rv: dict[str, Any], cap: dict[str, Any]) -> dict[str, Any]:
    s4_primary = w["table_s4"]["primary"]
    base, short, defs = s4_primary["baseline"], s4_primary["short_statements_removed"], s4_primary["statement_definitions"]
    le, sup, review, mt = w["lengths"], w["support"], rv["review"], rv["maintenance"]
    b, third, matching = le["bare_and_supporting"], le["written_proof_by_third"], w["table_s5"]["matching"]
    shares = ("support_one_main_theorem", "support_one_paper")
    moments = {m: {f"{k}_percent": ci({"value": x[k], "ci": mt["ci"][m][k]}, 0, 100) for k in ("shorter", "longer")}
               | {"total_ratio": ci({"value": x["total_ratio"], "ci": mt["ci"][m]["total_ratio"]})}
               for m, x in mt["estimate"].items() if m in revisions.LATER}
    days = ("median_days_to_merge", "merged_median_days")
    quarters = [x | each({k: x[k] for k in days}, 1) | {"closed_unmerged_share": r(x["closed_unmerged_share"], 3)}
                for x in cap["days_to_merge_by_quarter"]]
    return {
        "displacement": {k: ci(base[k]) for k in ("D", "T")},
        "written_proof_ratio": {k: ci(v, 1) for k, v in w["written_proof_ratio"].items()},
        "displacement_D_short_statements_removed": ci(short["D"]),
        "displacement_D_statement_definitions": ci(defs["D"]),
        "statements_of_five_tokens_or_fewer_percent": each(le["short_statements"], 0, 100),
        "matching_ratio": ci(matching, 1) | {"matched": matching["matched"]},
        "bare_proof_median": {"openai": r(b["A_bare"], 0), "human": r(b["B_bare"], 0)},
        "supporting_lemmas_median": {"openai": r(b["A_supporting"], 0), "human": r(b["B_supporting"], 0)},
        "supporting_lemmas_ratio": r(le["supporting_lemmas_ratio"], 0),
        "supporting_declarations_median": r(le["supporting_declarations_median"], 0),
        "single_main_theorem_longer_than_median_project_percent": r(100 * le["longer_than_median_project"], 0),
        "theorem_proof_median": each(le["theorem_proof_median"]),
        "helper_share_percent": each(le["helper_share"], 0, 100),
        "mathlib_theorems_reaching_median_debt": le["mathlib_reaching_median_debt"],
        "written_proof_median_by_third": {"cuts": [r(x, 1) for x in third["cuts"]]}  # Fig. 4(e)
        | {g: [r(x, 0) for x in third[g]] for g in ("mathlib", "B", "A")},
        "crouzeix": each(le["crouzeix"]),
        "supporting_declarations": {"declarations": sup["supporting_declarations"]}  # Appendix H
        | {f"{k}_percent": r(100 * sup[k], 0) for k in shares}
        | _statement_defs(sup)
        | {"recomputed_equal": f"{sup['recomputed_equal']}/{sup['theorems']}", "human": _statement_defs(sup["human"])},
        "review": {k: review[k] for k in ("theorems", "projects", "same", "shorter", "longer")}  # Fig. 5(a)
        | {"shorter_share_of_changed_percent": ci(review["shorter_share_of_changed"], 0, 100)}
        | {k: ci(review[k]) for k in ("median_ratio_of_changed", "debt_lowered")}
        | {"shortening_factor": r(review["review_factor"])},
        "maintenance": {"theorems": mt["theorems"], "found_percent": each(mt["found"], 0, 100)}  # Fig. 5(b), (c)
        | {"median_years_to_measured": r(mt["median_years_to_measured"], 1), "by_moment": moments}
        | {"debt_lowered": ci({"value": mt["estimate"]["debt_lowered"], "ci": mt["ci"]["debt_lowered"]})}
        | {"debt_lowered_development": ci({"value": mt["estimate"]["debt_lowered_development"],
                                           "ci": mt["ci"]["debt_lowered_development"]})}
        | {"shortening_per_year_percent": r(100 * mt["shortening_per_year"], 1)}
        | {k: each(mt[k]) for k in ("years_to_close", "years_to_close_at_fastest_rate")}
        | {"unchanged_lines": mt["unchanged_lines"]},
        "release_revisions": {k: rv["release"][k] for k in ("theorems", "changed")} | {"days": r(rv["release"]["days"], 0)},
        "review_capacity": {k: cap[k] for k in ("month", "report_month")} | {"backlog": cap["backlog_all"]}  # Appendix I, Fig. S5
        | {"release_declarations": cap["release_declarations"]}
        | {"declarations_per_human_pull_request": r(cap["declarations_per_human_pull_request"], 1)}
        | {"pull_requests_equivalent": r(cap["pull_requests_equivalent"], -3), "times_backlog": r(cap["times_backlog"], 0)}
        | {"declarations_per_month": r(cap["declarations_per_month"], 0),
           "months_at_recent_rate": r(cap["months_at_recent_rate"], 0)}
        | {"monthly": cap["monthly"], "days_to_merge_by_quarter": quarters},
    }

def _native(x: Any) -> Any:
    """numpy scalars as Python numbers; anything else is an error."""
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"{type(x).__name__} is not a number of the paper")


def run(work: Workdir, graphs: int = statistics.GRAPHS) -> dict[str, Any]:
    """Run the analysis; ``graphs`` random graphs per null model (0 skips the null models)."""
    work.results.mkdir(parents=True, exist_ok=True)
    data = load(work)
    logger.info("theorems: %d Mathlib, %d AI, %d human", len(data.theorems), len(data.openai), len(data.human["full"]))
    d, a, c = describe.run(data), association.run(data), calls.run(data)
    n, w = nulls.run(data, c["subsamples"], graphs), written.run(data)
    rv, cap = revisions.run(data, w), capacity.run(data)
    _tables(work, d, a, w, rv, c)
    out = {
        "samples": _samples(d["screening"]),
        "coordinates": _coordinates(d["examples"], d["correlations"]),
        "called": _called(data.cutoff, a, c, n),
        "written": _written(w, rv, cap),
    }
    with open(work.results / "results.json", "w") as f:
        json.dump(out, f, indent=1, default=_native)
        f.write("\n")
    logger.info("wrote %s", work.results)
    return out
