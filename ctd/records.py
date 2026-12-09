"""Single source of truth for reading ``data/records/``.

No other module reads ``data/records/sources/`` or ``data/records/census/`` directly.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pandas as pd

from ctd import fields
from ctd.workdir import Workdir

SAMPLES = ("primary", "extended", "full")
TIME_CUTOFF = "2025-06-01"
PROFESSIONAL = "professional mathematician"
READ_BY_HAND = ("Y", "N-infra", "N-unverified")

SEARCHES = (
    ("GitHub search, language Lean", "github-language-search"),
    ("README mentions a blueprint or Mathlib", "github-readme-search"),
    ("Seven public lists", "public-list"),
)
FUNNEL = (
    ("Screening", "Lean 4 with Mathlib"),
    ("Eligibility", "Research-level and human-led"),
    ("Inclusion", "Measured at the chosen version"),
    ("Inclusion", "Full sample, with a proved main theorem"),
    ("Inclusion", "Primary sample, time and authorship criteria"),
)
INCLUSION_STEPS = tuple(label for stage, label in FUNNEL if stage == "Inclusion")


def _tsv(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df


def sources(work: Workdir) -> dict[str, Any]:
    return tomllib.loads((work.records / "sources" / "sources.toml").read_text(encoding="utf-8"))


def toolchains(work: Workdir) -> dict[str, str]:
    df = _tsv(work.records / "sources" / "lean_toolchains.tsv", ("toolchain", "commit"))
    return dict(zip(df["toolchain"], df["commit"], strict=True))


def mathlib_pull_requests_raw(work: Workdir) -> pd.DataFrame:
    return _tsv(
        work.records / "sources" / "mathlib_pull_requests.tsv",
        ("number", "author", "created", "closed", "merged", "bors_merged", "ai_label"),
    )


def census(work: Workdir) -> pd.DataFrame:
    return _tsv(
        work.records / "census" / "census.tsv",
        (
            "repo",
            "source",
            "round",
            "step",
            "reason",
            "first_round_label",
            "first_ai_commit",
            "false_ai_attribution",
            "first_commit",
            "lead",
        ),
    )


def first_round_screening(work: Workdir) -> pd.DataFrame:
    return _tsv(work.records / "census" / "first_round.tsv", ("repo", "label"))


def main_results(work: Workdir) -> pd.DataFrame:
    """Proved human main theorems (deduplicated per declaration) with project-shared weights summing to 1 per repository."""
    df = _tsv(work.records / "census" / "human_main_theorems.tsv", ("repo", "goal", "declaration"))
    if (df["declaration"] == "").any():
        raise ValueError("human_main_theorems.tsv contains an empty declaration name")
    kept = df.copy()
    n_goals = kept.groupby("repo")["goal"].transform("nunique").to_numpy(dtype=float)
    n_in_goal = kept.groupby(["repo", "goal"])["goal"].transform("size").to_numpy(dtype=float)
    kept["weight"] = 1.0 / n_goals / n_in_goal
    grouped = kept.groupby(["repo", "declaration"], sort=False, as_index=False).agg(
        goal=("goal", lambda s: "+".join(dict.fromkeys(s))), weight=("weight", "sum")
    )
    return pd.DataFrame(grouped).reset_index(drop=True)


def measured_projects(work: Workdir) -> pd.DataFrame:
    """The 110 census projects with a proved main theorem (shared by ``fetch``, ``measure`` and ``analysis``)."""
    df = _tsv(work.records / "census" / "human_projects.tsv", ("repo", "commit", "project_directory", "sample", "msc"))
    if df["repo"].nunique() != len(df) or not set(df["sample"]).issubset(SAMPLES):
        raise ValueError("human_projects.tsv must have one valid sample tier per unique repository")
    cen, mains = census(work), main_results(work)
    last_step = FUNNEL[-1][1]
    full_repos = set(cen.loc[cen["step"] == last_step, "repo"])
    primary_repos = set(cen.loc[(cen["step"] == last_step) & (cen["reason"] == ""), "repo"])
    if set(df["repo"]) != full_repos or set(df["repo"]) != set(mains["repo"]):
        raise ValueError("full sample mismatch across census.tsv, human_projects.tsv and human_main_theorems.tsv")
    if set(df.loc[df["sample"] == "primary", "repo"]) != primary_repos:
        raise ValueError("primary sample mismatch between census.tsv and human_projects.tsv")
    sub = df.filter(items=["repo", "commit", "project_directory"]).assign(
        tier=df["sample"].to_numpy(), field=[fields.msc_group(int(m)) for m in df["msc"]]
    )
    return sub.sort_values("repo", ignore_index=True)
