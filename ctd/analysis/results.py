"""Run the whole analysis and write the paper's numbers.

Writes to ``<work>/results/`` (the repository's ``data/results/`` by default):

- the tables of the paper as TSV, as printed: Table 1 (the mean value theorem) and Supplementary Tables S1 (the corners of
  the cube), S2 (association), S3 (samples), S4 (displacement), S5 (ratios) and S6 (census);
- ``results.json``: every other number that the paper reports, grouped as the paper is (samples, coordinates, the
  theorems called, the main theorems written), at the precision that the paper prints. A number that is a cell of a
  table is only in the table;
- the points of Fig. 3 and Fig. 5(a), the two figures whose points the analysis computes: ``fig3_points.tsv`` and
  ``fig5a_points.tsv``.

Every number is rounded once, here, to the digits the paper prints, so that results computed on different machines agree.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from ctd import statistics
from ctd.analysis.called import association, equal_size, inputs, overlap, positions, robustness
from ctd.analysis.called.nulls import acyclic
from ctd.analysis.called.nulls import calls as null_calls
from ctd.analysis.called.nulls import overlap as null_overlap
from ctd.analysis.coordinates import correlations, examples
from ctd.analysis.samples import census, main_theorems, mathlib
from ctd.analysis.samples import table as sample_table
from ctd.analysis.samples.census import SAMPLES
from ctd.analysis.samples.main_theorems import human_main_results, openai_main_results, with_coordinates
from ctd.analysis.written import capacity
from ctd.analysis.written.comparison import displacement, lengths, ratio, support
from ctd.analysis.written.shortening import mathlib as maintenance
from ctd.analysis.written.shortening import projects as review
from ctd.analysis.written.shortening import release
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

TABLE_S4 = {
    "baseline": "Baseline",
    "alternative_unfolding": "Alternative unfolding",
    "recent_lean": "Recent versions of Lean only",
    "whole_project": "Written length over the whole project",
    "papers_resampled": "AI main theorems of one paper resampled together",
    "short_statements_removed": "Statements of five tokens or fewer removed",
    "bins_unfolded_statement": "Bins by unfolded statement length",
}
TABLE_S2 = {
    "baseline": "Baseline",
    "role": "Role of the theorem also fixed",
    "no_simp": "Simplification lemmas removed",
    "unchanged": "Theorems unchanged since entry",
    "all_entry_dates": "All entry dates outside the porting period",
    "bare_proof": "Bare proof length only",
    "supporting_by_name_line": "Supporting lemmas from the commit that last changed the name's line",
}
TABLE_S5 = {
    "written_statement": "Written statement length",
    "unfolded_statement": "Unfolded statement length",
    "written_and_unfolded_statement": "Written and unfolded statement length",
    "unfolded_statement_and_proof": "Unfolded statement length and unfolded proof length",
    "all_three": "All three lengths",
}
SAME_MATHEMATICS = "unfolded_statement_and_proof"  # the regression of "roughly 7 times" (Results, Fig. 4(d))


def r(x, digits: int = 2) -> float | int:
    """A number as the paper prints it: ``digits`` decimals (an integer for 0 or fewer)."""
    value = round(float(x), digits) + 0.0  # no negative zero
    return int(value) if digits <= 0 else value


def with_interval(value, ci, digits: int = 2, scale: float = 1.0) -> dict:
    return {"value": r(value * scale, digits), "ci": [r(ci[0] * scale, digits), r(ci[1] * scale, digits)]}


def with_range(x: dict, digits: int = 1, scale: float = 100.0) -> dict:
    """A statistic averaged over random subsamples or graphs, with the central 95% of them."""
    return {"value": r(x["value"] * scale, digits), "range": [r(x["range"][0] * scale, digits), r(x["range"][1] * scale, digits)]}


def fixed(x, digits: int = 2) -> str:
    """A number as the paper prints it in a table, with its trailing zeros."""
    return f"{r(x, digits):.{digits}f}"


def _cell(value, ci, digits: int = 2, sign: bool = False) -> str:
    form = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{form.format(r(value, digits))} [{r(ci[0], digits):.{digits}f}, {r(ci[1], digits):.{digits}f}]"


def _tables(work: Workdir, examples_: dict, s3: pd.DataFrame, shape: dict, robust: dict, ratios: dict, the_census) -> None:
    t = work.results
    mvt = examples_["mean_value_theorem"]
    pd.DataFrame(
        [
            {
                "S_w": mvt["S_w"],
                "S_u": mvt["S_u"],
                "P_w": mvt["P_w"],
                "P_b": mvt["P_b"],
                "lemma_written_for_it": mvt["P_w"] - mvt["P_b"],
                "P_u": mvt["P_u"],
                **{c: fixed(mvt[c]) for c in ("C", "T", "D", "delta")},
            }
        ]
    ).to_csv(t / "table_1_mean_value_theorem.tsv", sep="\t", index=False)
    pd.DataFrame([{"theorem": n, **{c: fixed(v, 1) for c, v in x.items()}} for n, x in examples_["corners"].items()]).to_csv(
        t / "table_s1_corners.tsv", sep="\t", index=False
    )
    rows = []
    for key, label in TABLE_S2.items():
        o = robust[key]["odds_ratio_per_doubling"]
        cells = {g: _cell(o[g]["value"], o[g]["ci"]) if g in o else "" for g in association.LINES}
        rows.append({"specification": label, "theorems": robust[key]["theorems"], **cells})
    pd.DataFrame(rows).to_csv(t / "table_s2_association.tsv", sep="\t", index=False)
    s3 = s3.copy()
    for c in ("D", "T", "delta", "delta_q1", "delta_q3"):
        s3[c] = s3[c].map(fixed)
    s3.to_csv(t / "table_s3_samples.tsv", sep="\t", index=False)
    rows = [
        {
            "definition": label,
            **{s: _cell(shape[s][key]["delta"]["point"], shape[s][key]["delta"]["ci"], sign=True) for s in SAMPLES},
        }
        for key, label in TABLE_S4.items()
    ]
    rows.append({"definition": "Projects", **{s: str(shape[s]["baseline"]["n"]["B"]) for s in SAMPLES}})
    rows.append(
        {"definition": "Projects on recent versions of Lean", **{s: str(shape[s]["recent_lean"]["n"]["B"]) for s in SAMPLES}}
    )
    pd.DataFrame(rows).to_csv(t / "table_s4_displacement.tsv", sep="\t", index=False)
    pd.DataFrame(
        [{"lengths held fixed": label, "ratio": _cell(ratios[k]["value"], ratios[k]["ci"], 1)} for k, label in TABLE_S5.items()]
    ).to_csv(t / "table_s5_ratio.tsv", sep="\t", index=False)
    census.table(the_census).to_csv(t / "table_s6_census.tsv", sep="\t", index=False)


def _samples(screening: dict) -> dict:
    return {
        "census": {
            "first_round_projects": screening["first_round_projects"],
            "first_pass_recall_percent": r(100 * screening["first_pass_recall"], 1),
            "repositories_with_ai_commit": screening["repositories_with_ai_commit"],
            "earliest_ai_commit_month": str(screening["earliest_ai_commit"])[:7],
            "earliest_ai_commit_false_positives": screening["earliest_ai_commit_false_positives"],
            "created_before_cutoff": screening["created_before_cutoff"],
            "later_with_professional_lead": screening["later_with_professional_lead"],
        }
    }


def _coordinates(examples_: dict, corr: dict) -> dict:
    c, f, mvt = examples_["circulant_hadamard"], examples_["fermat"], examples_["mean_value_theorem"]
    return {
        "circulant_hadamard": {
            "S_w": c["S_w"],
            "P_w": c["P_w"],
            "delta": r(c["delta"]),
            "P_w_times_mean_value_theorem": r(c["P_w"] / mvt["P_w"], 0),
        },
        "fermat_last_theorem": {
            "S_w": f["S_w"],
            "P_w_exponent_3": f["n3_P_w"],
            "P_w_exponent_0": f["n0_P_w"],
            "D_exponent_3": r(np.log(f["n3_P_w"] / f["S_w"]), 1),
            "D_exponent_0": r(np.log(f["n0_P_w"] / f["S_w"]), 1),
            "D_difference": r(f["D_difference"], 1),
        },
        "correlations": {k: {pair: r(v) for pair, v in x.items()} for k, x in corr.items()},
    }


def _called(
    calls: dict,
    robust: dict,
    pos: dict,
    ov: dict,
    nulls_calls: dict | None,
    nulls_overlap: dict | None,
    cycles: dict,
    cutoff: str,
) -> dict:
    o = calls["odds_ratio_per_doubling"]
    out: dict = {
        "entered_by": cutoff,
        "odds_lower_per_doubling_percent": {g: r(100 * (1 - o[g]["value"]), 0) for g in association.LINES},
        "ratio_of_odds_ratios": {k: with_interval(v["value"], v["ci"]) for k, v in calls["ratio_of_odds_ratios"].items()},
        "percentile_of_debt": {  # Fig. 2(a)
            g: {kind: with_interval(v["value"], v["ci"], 1) for kind, v in x.items()}
            for g, x in calls["percentile_median"].items()
        },
        "share_called_by_debt_bin": {  # Fig. S3(a)
            g: [with_interval(v["value"], v["ci"]) for v in x] for g, x in calls["share_by_debt_bin"].items()
        },
        "slope_by_unfolded_proof_bin": {  # Fig. S3(b)
            g: [with_interval(v["value"], v["ci"], 3) for v in x] for g, x in calls["slope_by_unfolded_bin"].items()
        },
        "slopes_above_shortest_fifth": calls["slopes_above_shortest_fifth"],
        "role_shares_percent": {k: r(100 * v, 0) for k, v in robust["shares"].items()},
        "strongly_connected_components": {
            "components": cycles["components"],
            "declarations": cycles["in_components"],
            "share_percent": r(cycles["share_percent"]),
        },
    }
    u, res = pos["used"], pos["used_residual"]
    out["debt_of_theorems_called"] = {  # Fig. 3
        "openai": with_interval(u["openai"]["value"], u["openai"]["ci"]),
        "human": with_interval(u["human"]["value"], u["human"]["ci"]),
        "difference": with_interval(u["difference"]["value"], u["difference"]["ci"]),
        "mathlib_median": r(pos["mathlib"]["median_delta"]),
        "openai_at_equal_size": with_range(pos["used_equal_size"]["used"], 2, 1.0),
        "residual": {
            "openai": with_interval(res["openai"]["value"], res["openai"]["ci"]),
            "human": with_interval(res["human"]["value"], res["human"]["ci"]),
            "difference": with_interval(res["difference"]["value"], res["difference"]["ci"]),
        },
        "units": pos["units"],
    }
    out["overlap_percent"] = {  # Appendix E, Fig. S4
        "observed": with_range(ov["overlap"]),
        "independent": r(100 * ov["overlap_independent"]["value"], 1),
        "one_project_share_by_calling_files": [
            {"files": x["files"], "share": r(100 * x["share"], 0)} for x in ov["one_project_share"]
        ],
    }
    if nulls_overlap:
        out["overlap_percent"]["curveball"] = with_range(nulls_overlap["curveball"])
        out["overlap_percent"]["erdos_renyi"] = with_range(nulls_overlap["erdos_renyi"])
    out["calls_to_top_one_percent_percent"] = {  # Appendix F
        "openai": with_range(ov["top_share"]["openai"]),
        "human": r(100 * ov["top_share"]["projects"], 1),
        "mathlib_contributors": r(100 * ov["top_share"]["other_authors"], 1),
    }
    if nulls_calls:
        main = nulls_calls["order"]
        out["null_model_of_calls"] = {  # Appendix C, Fig. 2(b)
            "graphs": nulls_calls["graphs"],
            "odds_ratio_mean": {g: r(main["adjusted"][g]["null_mean"]) for g in association.LINES},
            "odds_ratio_range": {g: [r(x) for x in main["adjusted"][g]["null_range"]] for g in association.LINES},
            "p": {
                f"{mode}/{model}": {g: r(nulls_calls[mode][model][g]["p_below_null"], 3) for g in association.LINES}
                for mode in null_calls.MODES
                for model in ("adjusted", "unadjusted")
            },
        }
    return out


def _written(shape: dict, ratios: dict, lens: dict, sup: dict, rev: dict, maint: dict, rel: dict, cap: dict) -> dict:
    base, short = shape["primary"]["baseline"], shape["primary"]["short_statements_removed"]
    b = lens["bare_and_supporting"]
    out = {
        "displacement": {c: with_interval(base[c]["point"], base[c]["ci"]) for c in ("D", "T")},
        "written_proof_ratio": {  # e^{Delta D}: "roughly 20 times", and without the shortest statements
            "same_field_and_third": with_interval(np.exp(base["D"]["point"]), np.exp(base["D"]["ci"]), 1),
            "short_statements_removed": with_interval(np.exp(short["D"]["point"]), np.exp(short["D"]["ci"]), 1),
        },
        "displacement_D_short_statements_removed": with_interval(short["D"]["point"], short["D"]["ci"]),
        "statements_of_five_tokens_or_fewer_percent": {k: r(100 * v, 0) for k, v in lens["short_statements"].items()},
        "matching_ratio": {
            **with_interval(ratios["matching"]["value"], ratios["matching"]["ci"], 1),
            "matched": ratios["matching"]["matched"],
        },
        "bare_proof_median": {"openai": r(b["A_bare"], 0), "human": r(b["B_bare"], 0)},
        "supporting_lemmas_median": {"openai": r(b["A_supporting"], 0), "human": r(b["B_supporting"], 0)},
        "supporting_lemmas_ratio": r(b["A_supporting"] / b["B_supporting"], 0),
        "supporting_declarations_median": r(lens["supporting_declarations_median"], 0),
        "single_main_theorem_longer_than_median_project_percent": r(
            100 * lens["single_main_theorem_against_projects"]["longer_than_median_project"], 0
        ),
        "theorem_proof_median": {g: r(v, 0) for g, v in lens["theorem_proof_median"].items()},
        "helper_share_percent": {g: r(100 * v, 0) for g, v in lens["helper_share"].items()},
        "mathlib_theorems_reaching_median_debt": lens["mathlib_reaching_median_debt"],
        "written_proof_median_by_third": {  # Fig. 4(e)
            "cuts": [r(x, 1) for x in lens["written_proof_by_third"]["cuts"]],
            **{g: [r(x, 0) for x in lens["written_proof_by_third"][g]] for g in ("mathlib", "B", "A")},
        },
        "crouzeix": {n: r(w, 0) for n, w in lens["crouzeix"].items()},
        "supporting_declarations": {  # Appendix H
            "declarations": sup["supporting_declarations"],
            "support_one_main_theorem_percent": r(100 * sup["support_one_main_theorem"], 0),
            "support_one_paper_percent": r(100 * sup["support_one_paper"], 0),
            "statement_uses_definitions_percent": r(100 * sup["statement_uses_definitions"], 0),
            "definitions_median": r(sup["definitions_median"], 0),
            "statement_with_definitions_median": r(sup["statement_with_definitions_median"], 0),
            "D_with_definitions_median": r(sup["D_with_definitions_median"]),
        },
        "review": {  # Fig. 5(a)
            "theorems": rev["theorems"],
            "projects": rev["projects"],
            "same": rev["same"],
            "shorter": rev["shorter"],
            "longer": rev["longer"],
            "shorter_share_of_changed_percent": with_interval(
                rev["shorter_share_of_changed"], rev["shorter_share_of_changed_ci"], 0, 100
            ),
            "median_ratio_of_changed": with_interval(rev["median_ratio_of_changed"], rev["median_ratio_of_changed_ci"]),
            "debt_lowered": with_interval(rev["debt_lowered"], rev["debt_lowered_ci"]),
            "shortening_factor": r(rev["review_factor"]),
        },
        "maintenance": {  # Fig. 5(b), (c)
            "theorems": maint["kept"],
            "found_percent": {m: r(100 * v, 0) for m, v in maint["found"].items()},
            "median_years_to_measured": r(maint["median_years_to_measured"], 1),
            "by_moment": {
                m: {
                    "shorter_percent": with_interval(maint["estimate"][m]["shorter"], maint["ci"][m]["shorter"], 0, 100),
                    "longer_percent": with_interval(maint["estimate"][m]["longer"], maint["ci"][m]["longer"], 0, 100),
                    "total_ratio": with_interval(maint["estimate"][m]["total_ratio"], maint["ci"][m]["total_ratio"]),
                }
                for m in maintenance.LATER
            },
            "debt_lowered": with_interval(maint["estimate"]["debt_lowered"], maint["ci"]["debt_lowered"]),
            "shortening_per_year_percent": r(100 * maint["shortening_per_year"], 1),
            "years_to_close": {k: r(v, 0) for k, v in maint["years_to_close"].items()},
            "years_to_close_at_fastest_rate": {k: r(v, 0) for k, v in maint["years_to_close_at_fastest_rate"].items()},
            "unchanged_lines": maint["unchanged_lines"],
        },
        "release_revisions": {k: rel[k] for k in ("theorems", "changed", "days")},
        "review_capacity": {  # Appendix I, Fig. S6, Discussion
            "month": cap["month"],
            "report_month": cap["report_month"],
            "backlog": cap["backlog_all"],
            "release_declarations": cap["release_declarations"],
            "declarations_per_human_pull_request": r(cap["declarations_per_human_pull_request"], 1),
            "pull_requests_equivalent": r(cap["pull_requests_equivalent"], -3),
            "times_backlog": r(cap["times_backlog"], 0),
            "monthly": cap["monthly"],
            "days_to_merge_by_quarter": [
                {**x, "median_days_to_merge": None if x["median_days_to_merge"] is None else r(x["median_days_to_merge"], 1)}
                for x in cap["days_to_merge_by_quarter"]
            ],
        },
    }
    return out


def _native(x):
    """numpy scalars as Python numbers; anything else is an error."""
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"{type(x).__name__} is not a number of the paper")


def run(work: Workdir, graphs: int = statistics.GRAPHS) -> dict:
    """Run the analysis; ``graphs`` random graphs per null model (0 skips the null models)."""
    work.results.mkdir(parents=True, exist_ok=True)
    the_census = census.read(work)
    first_pass = pd.read_csv(
        work.records / "annotations" / "research_level" / "first_round.tsv", sep="\t", dtype=str, keep_default_na=False
    )
    library = mathlib.load(work)
    human = human_main_results(work, "primary")
    main = with_coordinates(openai_main_results(work), human)
    primary_projects = sorted(human.unit.unique())
    cutoff = main_theorems.cutoff(main_theorems.version_dates(work, primary_projects))
    s3 = sample_table.table(work)
    examples_ = examples.run(library, main)
    logger.info("samples and coordinates done")

    shape = {s: displacement.run(work, s) for s in SAMPLES}
    baseline = displacement.assign_strata(main)
    ratios = ratio.run(baseline)
    gaps = {  # the ratios of written proof lengths that revision would have to close (Results)
        "same_field_and_statement_length": float(np.exp(shape["primary"]["baseline"]["D"]["point"])),
        "same_unfolded_lengths": ratios[SAME_MATHEMATICS]["value"],
    }
    lens = lengths.run(work, baseline, library, primary_projects)
    sup = support.run(work, baseline[baseline["sample"] == "A"])
    rev = review.run(work, library, primary_projects)
    maint = maintenance.run(work, library[mathlib.call_scope(library, cutoff)], gaps)
    rel = release.run(work)
    cap = capacity.run(work)
    logger.info("written main theorems done")

    data = inputs.load(work)
    y = data.theorems
    calls = association.run(y, y.y_other, y.y_openai, y.y_projects, data.version_p25)
    robust = robustness.run(y, data.version_p25, calls)
    subsamples = equal_size.draws(data)
    pos = positions.run(data, subsamples)
    ov = overlap.run(data, subsamples)
    cycles = acyclic.components(work)
    nulls_calls = null_calls.run(work, data, graphs) if graphs else None
    nulls_overlap = null_overlap.run(data, subsamples, graphs) if graphs else None
    logger.info("theorems called done")

    _tables(work, examples_, s3, shape, robust, ratios, the_census)
    pd.DataFrame(
        [
            {"group": g, "unit": u, "median_debt": r(v), "median_residual": r(pos["points_residual"][g][u])}
            for g in ("openai", "human")
            for u, v in pos["points"][g].items()
        ]
    ).to_csv(work.results / "fig3_points.tsv", sep="\t", index=False)
    pd.DataFrame({k: [r(x, 0) for x in v] for k, v in rev["points"].items()}).to_csv(
        work.results / "fig5a_points.tsv", sep="\t", index=False
    )
    out = {
        "samples": _samples(census.screening(the_census, first_pass)),
        "coordinates": _coordinates(examples_, correlations.run(library)),
        "called": _called(calls, robust, pos, ov, nulls_calls, nulls_overlap, cycles, cutoff),
        "written": _written(shape, ratios, lens, sup, rev, maint, rel, cap),
    }
    with open(work.results / "results.json", "w") as f:
        json.dump(out, f, indent=1, default=_native)
        f.write("\n")
    logger.info("wrote %s", work.results / "results.json")
    return out
