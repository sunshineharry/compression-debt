"""The work directory shared by the three entry points.

``downloads/``, ``tables/`` and ``results/`` live under ``--work`` (default: ``data/`` of this repository);
``records/`` is always the repository's own ``data/records/``.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

REPOSITORY_DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Workdir:
    root: Path

    @property
    def records(self) -> Path:
        return REPOSITORY_DATA / "records"

    @property
    def downloads(self) -> Path:
        return self.root / "downloads"

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def results(self) -> Path:
        return self.root / "results"


def parse_args(description: str, argv: list[str] | None = None) -> Workdir:
    """Parse ``--work`` and configure logging once; every entry point starts here."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--work", type=Path, default=REPOSITORY_DATA, help="directory holding downloads/, tables/, results/")
    root = parser.parse_args(argv).work.resolve()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return Workdir(root)
