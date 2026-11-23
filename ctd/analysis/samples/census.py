"""The census of human-led Lean projects and the samples drawn from it.

Paper: Methods, "Samples of AI and human main theorems"; Supplementary Table S6 (census, following PRISMA 2020).

``census.tsv`` records, for every repository of the frame, where it was found, the step of Table S6 at which it leaves the
census and why, and the judgments made at the census date (the first-round hand label, the first commit attributed to AI,
the first commit of a census project and whether its lead is a verified professional mathematician). Everything here is
counted from those records; the language model's first-pass labels on the first-round repositories are in
``annotations/research_level/first_round.tsv``.
"""

from __future__ import annotations

import pandas as pd

from ctd.workdir import Workdir

SAMPLES = ("primary", "extended", "full")
TIME_CUTOFF = "2025-06-01"  # the earliest commit attributed to AI in the census dates from July 2025
PROFESSIONAL = "professional mathematician"
RESEARCH_EXPERIENCE = "research experience"
# A first-pass label sends a repository to be read by hand: research level, uncertain, a library aimed at a research goal,
# or a README that is only a template and too sparse to judge.
READ_BY_HAND = ("Y", "N-infra", "N-unverified")

SEARCHES = (
    ("GitHub search, language Lean", "github-language-search"),
    ("README mentions a blueprint or Mathlib", "github-readme-search"),
    ("Seven public lists (first round)", "public-list"),
)
SCREENING = ("Lean 4 with Mathlib", "Research level, first pass by language model")
ELIGIBILITY = ("Led by people, from git history", "Read by hand")
# a repository that stops at one of these steps of Table S6, below the census, is a census project
INCLUSION = ("Time and authorship criteria", "Measured at the chosen version", "Primary sample: with a proved main result")


def read(work: Workdir) -> pd.DataFrame:
    return pd.read_csv(work.records / "census.tsv", sep="\t", dtype=str, keep_default_na=False)


def sample_of(census: pd.DataFrame) -> pd.Series:
    """The smallest sample each census project belongs to ('' for a repository outside the census).

    Primary: created before June 2025, or led by a verified professional mathematician. Extended: led by an author with
    documented research experience whose position cannot be verified. Full: every other census project.
    """
    project = census.step.isin(INCLUSION)
    primary = (census.first_commit < TIME_CUTOFF) | (census.lead == PROFESSIONAL)
    out = pd.Series("", index=census.index)
    out[project] = "full"
    out[project & (census.lead == RESEARCH_EXPERIENCE)] = "extended"
    out[project & primary] = "primary"
    return out


def projects(work: Workdir, sample: str) -> pd.DataFrame:
    """Census projects of a sample (each sample contains the previous ones), indexed by repository."""
    census = read(work)
    rank = sample_of(census).map(lambda s: SAMPLES.index(s) if s else len(SAMPLES))
    return census[rank <= SAMPLES.index(sample)].set_index("repo")


def table(census: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Table S6: repositories down to the census and projects below it, with the exclusions of each step."""
    rows = []
    has = lambda tag: census.source.str.split(";").map(lambda s: tag in s)  # noqa: E731
    for label, tag in SEARCHES:
        rows.append(("Identification", label, int(has(tag).sum()), ""))
    remaining = len(census)
    rows.append(("Identification", "Frame after removing duplicates", remaining, ""))

    def step(stage: str, label: str, at_step: pd.DataFrame) -> None:
        nonlocal remaining
        reasons = at_step.reason[at_step.reason != ""]  # the projects of the primary sample stop at its step without leaving
        remaining -= len(reasons)
        counts = reasons.value_counts()
        rows.append((stage, label, remaining, "; ".join(f"{n:,} {reason}" for reason, n in counts.items())))

    # The second round screens what the first round did not read; the first round's included projects rejoin at the census.
    first_round = census["round"] == "first"
    remaining -= int(first_round.sum())
    rows.append(
        (
            "Screening",
            "Not yet judged in the first round",
            remaining,
            f"{int(first_round.sum()):,} judged by hand in the first round",
        )
    )
    for label in SCREENING:
        step("Screening", label, census[(census.step == label) & ~first_round])
    for label in ELIGIBILITY:
        step("Eligibility", label, census[(census.step == label) & ~first_round])
    first = int((first_round & census.step.isin(INCLUSION)).sum())
    remaining += first
    rows.append(("Inclusion", f"Census ({first} first round, {remaining - first} second round)", remaining, ""))
    for label in INCLUSION:
        step("Inclusion", label, census[census.step == label])
    return pd.DataFrame(rows, columns=["stage", "step", "remaining", "excluded"])


def screening(census: pd.DataFrame, first_pass: pd.DataFrame) -> dict:
    """The numbers of Methods, "Samples": the model's recall on the first round, AI attribution, the two criteria."""
    hand = census[census.first_round_label != ""].set_index("repo").first_round_label
    label = first_pass.set_index("repo").label.reindex(hand.index)
    research = hand == "Y"
    sent = label.str.startswith("?") | label.isin(READ_BY_HAND)
    ai = census[census.first_ai_commit != ""]
    genuine = ai[ai.false_ai_attribution != "yes"]
    project = census[census.step.isin(INCLUSION)]
    early = project.first_commit < TIME_CUTOFF
    professional = ~early & (project.lead == PROFESSIONAL)
    return {
        "first_round_projects": int(((census["round"] == "first") & census.step.isin(INCLUSION)).sum()),
        "first_round_hand_judged": len(hand),
        "first_round_research_level": int(research.sum()),
        "first_pass_recall": float((sent & research).sum() / research.sum()),
        "repositories_with_ai_commit": len(ai),
        "earliest_ai_commit": genuine.first_ai_commit.min(),
        "earliest_ai_commit_false_positives": int((ai.false_ai_attribution == "yes").sum()),
        "created_before_cutoff": int(early.sum()),
        "later_with_professional_lead": int(professional.sum()),
        "time_and_authorship": int((early | professional).sum()),
    }
