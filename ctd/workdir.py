"""The work directory shared by the three entry points.

``downloads/``, ``tables/`` and ``results/`` live under ``--work`` (default: ``data/`` of this repository);
``records/`` is always the repository's own ``data/records/``.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPOSITORY_DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Workdir:
    root: Path

    @property
    def records(self) -> Path:
        return REPOSITORY_DATA / "records"

    @property
    def sources(self) -> Path:
        """Where each original comes from and the version it is pinned to."""
        return self.records / "sources"

    def recorded(self) -> dict:
        """sources.toml: where each original comes from and the commit it is pinned to."""
        return tomllib.loads((self.sources / "sources.toml").read_text())

    @property
    def downloads(self) -> Path:
        return self.root / "downloads"

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def results(self) -> Path:
        return self.root / "results"

    def measured_projects(self) -> pd.DataFrame:
        """The census projects that are downloaded and measured: those with a proved main theorem (the full sample),
        with the commit and the folder of the Lean project recorded in census.tsv."""
        census = pd.read_csv(self.records / "census.tsv", sep="\t", dtype=str, keep_default_na=False)
        goals = pd.read_csv(
            self.records / "annotations" / "main_results" / "result.tsv", sep="\t", dtype=str, keep_default_na=False
        )
        proved = set(goals.repo[goals["class"] == "theorem"])
        return census[census.repo.isin(proved)][["repo", "commit", "project_directory"]].reset_index(drop=True)
