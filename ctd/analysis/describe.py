"""The census (Table S6), the samples (Table S3), the worked examples and the correlations of the coordinates.

Paper: Methods, "Samples"; Table 1 and Fig. 1; Results (circulant Hadamard); Appendix B, Fig. S2 (Fermat's Last Theorem);
Table S1 (the corners of the cube); Appendix A.3, Fig. S1(d)-(f).
"""

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ctd import records
from ctd.analysis.data import AnalysisData, with_coordinates
from ctd.statistics import weighted_median, weighted_quantile

MEAN_VALUE_THEOREM = "exists_hasDerivAt_eq_slope"
FERMAT = ("fermatLastTheoremThree", "fermatLastTheoremFor_zero")
CIRCULANT_HADAMARD = "OAI.CirculantHadamard.exists_iff_order_one_or_four"
CORNERS = (  # Supplementary Table S1, in the order of the table
    "Set.Infinite.not_finite", "IsCompact.isBounded", "Multiset.card_powersetCard", "Real.pi_gt_d20",
    "WellFounded.exists_well_order_ge", "CauSeq.cauchy", "zorn_subset", "Nat.Prime.irrational_sqrt",
)
LABELS = {"primary": "Human, primary sample", "extended": "Human, extended sample", "full": "Human, full sample"}


def census_table(census: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Table S6: PRISMA funnel from the search frame down to the full (110) and primary (51) samples."""
    rows: list[tuple[str, str, int, str]] = []
    tags = [set(s.split(";")) for s in census["source"]]
    for label, tag in records.SEARCHES:
        if not (found := sum(tag in t for t in tags)):
            raise ValueError(f"no repository of census.tsv carries the source tag {tag!r} of records.SEARCHES")
        rows.append(("Identification", label, found, ""))
    remaining = len(census)
    rows.append(("Identification", "Frame after removing duplicates", remaining, ""))
    unknown = sorted(set(census["step"]) - {label for _, label in records.FUNNEL})
    if unknown:
        raise ValueError(f"unknown steps in census.tsv: {unknown}")
    for stage, label in records.FUNNEL:
        at = (census["step"] == label).to_numpy()
        reasons = pd.Series([r for r in census["reason"].to_numpy()[at] if r])
        remaining -= len(reasons)
        rows.append((stage, label, remaining, "; ".join(f"{n:,} {r}" for r, n in reasons.value_counts().items())))
    return pd.DataFrame(rows, columns=["stage", "step", "remaining", "excluded"])


def screening(census: pd.DataFrame, first_pass: pd.DataFrame) -> dict[str, Any]:
    """Methods, "Samples": the model's recall on the first round, AI attribution, the time and authorship criteria."""
    hand = {r: x for r, x in zip(census["repo"], census["first_round_label"], strict=True) if x}
    label = pd.Series([dict(zip(first_pass["repo"], first_pass["label"], strict=True)).get(r, "") for r in hand])
    research = np.array([x == "Y" for x in hand.values()])
    sent = (label.str.startswith("?") | label.isin(records.READ_BY_HAND)).to_numpy()
    ai = census.loc[census["first_ai_commit"] != ""]
    false_ai = (ai["false_ai_attribution"] == "yes").to_numpy()
    in_census = census["step"].isin(records.INCLUSION_STEPS)
    project = census.loc[in_census]
    early = (project["first_commit"] < records.TIME_CUTOFF).to_numpy()
    return {
        "first_round_projects": int(np.count_nonzero((census["round"] == "first") & in_census)),
        "first_pass_recall": float((sent & research).sum() / research.sum()),
        "repositories_with_ai_commit": len(ai),
        "earliest_ai_commit": str(min(ai["first_ai_commit"].to_numpy()[~false_ai])),
        "earliest_ai_commit_false_positives": int(false_ai.sum()),
        "created_before_cutoff": int(early.sum()),
        "later_with_professional_lead": int((~early & (project["lead"] == records.PROFESSIONAL).to_numpy()).sum()),
    }

def _row(label: str, t: pd.DataFrame, w: ArrayLike, projects: int | None) -> dict[str, Any]:
    medians = {"S_w": weighted_median(t["S_w"], w), "P_w": weighted_median(t["W"], w)}
    medians |= {c: weighted_median(t[c], w) for c in ("D", "T", "delta")}
    quartiles = {"delta_q1": weighted_quantile(t["delta"], w, 0.25), "delta_q3": weighted_quantile(t["delta"], w, 0.75)}
    return {"sample": label, "projects": projects, "results": len(t), "fields": len(set(t["field"]))} | medians | quartiles


def samples_table(data: AnalysisData) -> list[dict[str, Any]]:
    """Supplementary Table S3."""
    a, m = with_coordinates(data.openai), data.theorems.assign(W=data.theorems["P_w"])
    human = [_row(t, b, b["weight"], len(set(b["unit"]))) for s, t in LABELS.items() for b in [with_coordinates(data.human[s])]]
    return [_row("OpenAI release", a, np.ones(len(a)), None), *human, _row("Mathlib theorems", m, np.ones(len(m)), None)]


def examples(data: AnalysisData) -> dict[str, Any]:
    """Table 1, Table S1, the circulant Hadamard conjecture and Fermat's Last Theorem for exponents 3 and 0."""
    m = data.theorems.set_index("name")
    v, three, zero = (m.loc[n] for n in (MEAN_VALUE_THEOREM, *FERMAT))
    if three["S_w"] != zero["S_w"]:
        raise ValueError("the two Fermat statements must have the same written length")
    c = with_coordinates(data.openai).set_index("name").loc[CIRCULANT_HADAMARD]
    mvt = {k: int(v[k]) for k in ("S_w", "S_u", "P_w", "P_b", "P_u")} | {k: float(v[k]) for k in ("C", "T", "D", "delta")}
    return {
        "mean_value_theorem": mvt | {"lemma_written_for_it": mvt["P_w"] - mvt["P_b"]},
        "fermat": {"S_w": int(three["S_w"]), "n3_P_w": int(three["P_w"]), "n0_P_w": int(zero["P_w"])}
        | {"n3_D": float(three["D"]), "n0_D": float(zero["D"]), "D_difference": float(three["D"] - zero["D"])},
        "corners": {n: {k: float(m.loc[n, k]) for k in ("C", "T", "D")} for n in CORNERS},
        "circulant_hadamard": {"S_w": int(c["S_w"]), "P_w": int(c["W"]), "delta": float(c["delta"])}
        | {"P_w_times_mean_value_theorem": float(c["W"]) / mvt["P_w"]},
    }


def correlations(theorems: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Pearson correlations of (C, T), (C, D), (T, D) over all Mathlib theorems and within bins of field and period."""
    xyz = theorems.filter(items=["C", "T", "D"])
    within = xyz - xyz.groupby(theorems["layer"]).transform("mean")
    pairs = lambda x: {f"{a}{b}": float(np.corrcoef(x[a], x[b])[0, 1]) for a, b in (("C", "T"), ("C", "D"), ("T", "D"))}  # noqa: E731
    return {"all": pairs(xyz), "within_bins": pairs(within)}


def run(data: AnalysisData) -> dict[str, Any]:
    out = {"census_table": census_table(data.census), "screening": screening(data.census, data.first_round)}
    return out | {"samples_table": samples_table(data), "examples": examples(data), "correlations": correlations(data.theorems)}
