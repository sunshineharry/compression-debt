"""Download the public PyTorch libraries that a development can lean on, one release per library and year.

Paper: Supplementary Information, computer vision, "Libraries". For each year of the sample and each library on PyPI
the release is the latest stable one uploaded before 1 July of that year; before a library's first release it is the
first release (the measurement applies that fallback). torch comes from its GitHub release tag (torch/nn and
torch/functional.py only), detectron2, which is not on PyPI, from the tags below. Only Python files are kept.
"""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import tarfile
import zipfile
from pathlib import Path

from ctd.fetch.pytorch import net

logger = logging.getLogger(__name__)

PYPI = "https://pypi.org/pypi"
TORCH_REPOSITORY = "https://github.com/pytorch/pytorch.git"
DETECTRON2_REPOSITORY = "https://github.com/facebookresearch/detectron2.git"
# detectron2 releases by the year in which a paper used them; earlier years take the first of these.
DETECTRON2_TAGS = {2020: "v0.1.3", 2021: "v0.4", 2022: "v0.6", 2023: "v0.6", 2024: "v0.6", 2025: "v0.6", 2026: "v0.6"}
MAX_WHEEL_BYTES = 200_000_000
DOWNLOAD_TIMEOUT = 600
GIT_TIMEOUT = 1200


def choose_release(releases: dict[str, list[dict]], year: int) -> tuple[str, list[dict]] | None:
    """The latest stable release uploaded before 1 July of ``year``: (version, files)."""
    best: tuple[str, str, list[dict]] | None = None
    for version, files in releases.items():
        if not files or re.search(r"[a-z]", re.sub(r"post\d*", "", version.lower())):
            continue  # a pre-release or development release
        uploaded = min(f["upload_time"] for f in files)
        if uploaded < f"{year}-07-01" and (best is None or uploaded > best[0]):
            best = (uploaded, version, files)
    return (best[1], best[2]) if best else None


def pick_file(files: list[dict]) -> dict | None:
    """The pure-Python wheel if there is one, else the source distribution, else the smallest Linux wheel."""
    wheels = [f for f in files if f["filename"].endswith("py3-none-any.whl")]
    if wheels:
        return wheels[0]
    sources = [f for f in files if f["packagetype"] == "sdist"]
    if sources:
        return sources[0]
    linux = sorted(
        (f for f in files if f["filename"].endswith(".whl") and "manylinux" in f["filename"] and f["size"] < MAX_WHEEL_BYTES),
        key=lambda f: f["size"],
    )
    return linux[0] if linux else None


def _write_python_file(destination: Path, name: str, data: bytes) -> None:
    name = name.replace("\\", "/")
    if ".." in name.split("/") or name.startswith("/") or not name.endswith(".py"):
        return
    path = destination / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _unpack_python_files(blob: bytes, filename: str, destination: Path) -> None:
    if filename.endswith((".whl", ".zip")):
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            for info in archive.infolist():
                if info.filename.endswith(".py"):
                    _write_python_file(destination, info.filename, archive.read(info))
    else:
        with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
            for member in archive.getmembers():
                handle = archive.extractfile(member) if member.isfile() and member.name.endswith(".py") else None
                if handle:
                    _write_python_file(destination, member.name, handle.read())


def _download_pypi(files: list[dict], target: Path) -> bool:
    chosen = pick_file(files)
    if chosen is None:
        return False
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    _unpack_python_files(net.get(chosen["url"], DOWNLOAD_TIMEOUT), chosen["filename"], partial)
    partial.rename(target)
    return True


def _download_git(repository: str, tag: str, sparse: list[str] | None, target: Path) -> bool:
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    clone = ["clone", "-q", "--depth", "1", "--branch", tag, repository, str(partial)]
    if sparse:
        clone[2:2] = ["--filter=blob:none", "--sparse"]
    if net.git(clone, timeout=GIT_TIMEOUT).returncode:
        shutil.rmtree(partial, ignore_errors=True)
        return False
    if sparse and net.git(["sparse-checkout", "set", "--no-cone", *sparse], cwd=partial, timeout=GIT_TIMEOUT).returncode:
        shutil.rmtree(partial, ignore_errors=True)
        return False
    shutil.rmtree(partial / ".git")
    partial.rename(target)
    return True


def fetch_libraries(folder: Path, distributions: list[str], years: range) -> None:
    """Download every library release the years need and record which release each year uses in releases.json."""
    folder.mkdir(parents=True, exist_ok=True)
    releases: dict[str, dict[str, str]] = {}

    def keep(distribution: str, year: int, version: str, download) -> None:
        releases.setdefault(distribution, {})[str(year)] = version
        target = folder / f"{distribution}@{version}"
        if target.exists():
            return
        try:
            if not download(target):
                logger.error("%s %s: no file to download, skipped", distribution, version)
        except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError) as error:
            logger.error("%s %s: download failed (%s), skipped", distribution, version, error)

    for distribution in [*distributions, "torch"]:
        try:
            published = json.loads(net.get(f"{PYPI}/{distribution}/json", 120))["releases"]
        except (OSError, ValueError) as error:
            logger.error("%s: PyPI listing failed (%s), skipped", distribution, error)
            continue
        for year in years:
            chosen = choose_release(published, year)
            if chosen is None:
                continue
            version, files = chosen
            if distribution == "torch":
                keep(
                    distribution,
                    year,
                    version,
                    lambda t, v=version: _download_git(TORCH_REPOSITORY, f"v{v}", ["/torch/nn/**", "/torch/functional.py"], t),
                )
            else:
                keep(distribution, year, version, lambda t, f=files: _download_pypi(f, t))
    for year, tag in DETECTRON2_TAGS.items():
        if year in years:
            keep("detectron2", year, tag, lambda t, g=tag: _download_git(DETECTRON2_REPOSITORY, g, None, t))
    (folder / "releases.json").write_text(json.dumps(releases, indent=1, sort_keys=True))
    logger.info("libraries: %d distributions, releases written to releases.json", len(releases))
