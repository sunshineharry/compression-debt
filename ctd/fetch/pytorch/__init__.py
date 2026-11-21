"""Download of PyTorch research code and the public libraries it leans on (computer-vision sample)."""

from __future__ import annotations

import logging
import tomllib
from pathlib import Path

from ctd.fetch.pytorch.libraries import fetch_libraries
from ctd.fetch.pytorch.papers import fetch_papers
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

__all__ = ["fetch"]


def fetch(work: Workdir, records: Path) -> None:
    """Download the papers' repositories and the library releases recorded in data/records under downloads/pytorch."""
    with open(records / "sources.toml", "rb") as handle:
        sources = tomllib.load(handle)
    folder = work.downloads / "pytorch"
    fetch_libraries(folder / "libraries", records, sources["pytorch_libraries"]["releases"])
    fetch_papers(folder, records)
