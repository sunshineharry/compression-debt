"""Download of PyTorch research code and the public libraries it leans on (computer-vision sample)."""

from __future__ import annotations

import logging
import tomllib
from pathlib import Path

from ctd.fetch.pytorch import conferences
from ctd.fetch.pytorch.libraries import fetch_libraries
from ctd.fetch.pytorch.papers import fetch_papers
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

__all__ = ["fetch"]


def fetch(work: Workdir, records: Path) -> None:
    """Download the papers' repositories and the libraries named in sources.toml under downloads/pytorch."""
    with open(records / "sources.toml", "rb") as handle:
        sources = tomllib.load(handle)
    selected = [c["name"] for c in sources["computer_vision_papers"]["conference"]]
    unknown = [c for c in selected if c not in conferences.START]
    if unknown:
        raise ValueError(f"sources.toml lists conferences without a start date in ctd.fetch.pytorch.conferences: {unknown}")
    folder = work.downloads / "pytorch"
    years = range(min(conferences.START[c].year for c in selected), max(conferences.START[c].year for c in selected) + 1)
    fetch_libraries(folder / "libraries", sources["pytorch_libraries"]["pypi"], years)
    fetch_papers(folder, selected)
