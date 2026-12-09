"""Directory layout shared by ``fetch``, ``measure`` and ``analysis``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPOSITORY_DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Workdir:
    root: Path = REPOSITORY_DATA
    records: Path = REPOSITORY_DATA / "records"

    @property
    def downloads(self) -> Path:
        return self.root / "downloads"

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def lean(self) -> Path:
        return self.downloads / "lean"

    def project_checkout(self, repo: str) -> Path:
        return self.lean / "projects" / repo.replace("/", "__")
