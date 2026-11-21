"""The existing results a PyTorch development can lean on: declaration indexes of the public libraries, by year.

Paper: Supplementary Information, computer vision, "Libraries". For a paper of year y the libraries are the releases
that ``ctd.fetch`` chose for y (latest stable release uploaded before 1 July of y; before a library's first release
its first release), so a paper is measured against the libraries as they stood when it was written.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ctd.measure.pytorch.declarations import Declaration, scan_tree

logger = logging.getLogger(__name__)

# PyPI distribution -> top-level Python package. Order matters: where two distributions provide the same package
# (mmcv-full, mmcv) the later one wins, as the release maps below are merged in this order.
TOP_PACKAGE = {
    "torchvision": "torchvision",
    "timm": "timm",
    "mmcv-full": "mmcv",
    "mmcv": "mmcv",
    "mmengine": "mmengine",
    "mmdet": "mmdet",
    "mmsegmentation": "mmseg",
    "mmpose": "mmpose",
    "mmdet3d": "mmdet3d",
    "mmaction2": "mmaction",
    "transformers": "transformers",
    "diffusers": "diffusers",
    "einops": "einops",
    "open-clip-torch": "open_clip",
    "kornia": "kornia",
    "segment-anything": "segment_anything",
    "clip-anytorch": "clip",
    "peft": "peft",
    "basicsr": "basicsr",
    "torch-geometric": "torch_geometric",
    "ultralytics": "ultralytics",
    "lpips": "lpips",
    "torch": "torch",
    "detectron2": "detectron2",
}


def _package_root(directory: str, top: str) -> str:
    """The folder that contains the package ``top``, so that module paths start with its name."""
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames.sort()
        if os.path.basename(dirpath) == top and "__init__.py" in filenames:
            return os.path.dirname(dirpath)
        if f"{top}.py" in filenames:
            return dirpath
    return directory


def _index_release(task: tuple[str, str]) -> tuple[str, list[Declaration]]:
    """Declarations of one downloaded release, with module paths starting at the package name."""
    key, directory = task
    top = TOP_PACKAGE[key.split("@")[0]]
    declarations = []
    for decl in scan_tree(_package_root(directory, top), all_vendored=True).declarations:
        parts = decl.module.split(".")
        if top in parts:
            decl.module = ".".join(parts[parts.index(top) :])
            declarations.append(decl)
    return key, declarations


class Libraries:
    """Release maps and declaration indexes of all libraries, read from ``<downloads>/pytorch/libraries``."""

    def __init__(self, folder: Path, years: set[int]) -> None:
        releases = json.loads((folder / "releases.json").read_text())
        unknown = set(releases) - set(TOP_PACKAGE)
        if unknown:
            raise ValueError(f"releases.json lists libraries without a top-level package: {sorted(unknown)}")
        # top package -> year -> release key ("<distribution>@<version>")
        self._by_top: dict[str, dict[int, str]] = {}
        for distribution in TOP_PACKAGE:
            for year, version in releases.get(distribution, {}).items():
                self._by_top.setdefault(TOP_PACKAGE[distribution], {})[int(year)] = f"{distribution}@{version}"
        wanted = {key for top in self._by_top for key in (self._key(top, y) for y in years)}
        present = {k: str(folder / k) for k in wanted if (folder / k).is_dir()}
        for key in sorted(wanted - set(present)):
            logger.warning("library release %s was not downloaded; it is left out of the existing results", key)
        with ProcessPoolExecutor() as pool:
            self._declarations = dict(pool.map(_index_release, sorted(present.items())))
        logger.info("indexed %d library releases", len(self._declarations))

    def _key(self, top: str, year: int) -> str:
        by_year = self._by_top[top]
        if year in by_year:
            return by_year[year]
        return by_year[min(by_year)] if year < min(by_year) else by_year[max(by_year)]

    def for_year(self, year: int) -> dict[str, list[Declaration]]:
        """Declarations of every library as it stood in ``year``, by top-level package."""
        out = {}
        for top in self._by_top:
            key = self._key(top, year)
            if key in self._declarations:
                out[top] = self._declarations[key]
        return out
