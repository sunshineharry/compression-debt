"""Download the public PyTorch libraries that a development can lean on, one release per library and year, as recorded.

Paper: Supplementary Information, computer vision, "Libraries". sources.toml names the release each library has in each year
and data/records/pytorch_library_files.tsv the file of that release (PyPI: file name, address and SHA-256) or, for torch and
detectron2, the tag and the commit it points to. A download whose hash or commit differs from the record is discarded. Only
Python files are kept. How the releases were chosen (the latest stable release uploaded before 1 July of the year) is written in
sources.toml; the download does not repeat that choice.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import shutil
import tarfile
import zipfile
from pathlib import Path

from ctd.fetch.pytorch import net

logger = logging.getLogger(__name__)

DOWNLOAD_TIMEOUT = 600
GIT_TIMEOUT = 1200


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


def _download_pypi(row: dict[str, str], target: Path) -> str:
    """Download the recorded file of a PyPI release; "" if its SHA-256 is the recorded one, else what went wrong."""
    blob = net.get(row["url"], DOWNLOAD_TIMEOUT)
    if hashlib.sha256(blob).hexdigest() != row["sha256_or_commit"]:
        return "SHA-256 differs from the record"
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    _unpack_python_files(blob, row["file_or_tag"], partial)
    partial.rename(target)
    return ""


def _download_git(row: dict[str, str], sparse: list[str] | None, target: Path) -> str:
    """Clone the recorded tag of torch or detectron2; "" if it is the recorded commit, else what went wrong."""
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    clone = ["clone", "-q", "--depth", "1", "--branch", row["file_or_tag"], row["repository"], str(partial)]
    if sparse:
        clone[2:2] = ["--filter=blob:none", "--sparse"]
    if net.git(clone, timeout=GIT_TIMEOUT).returncode:
        shutil.rmtree(partial, ignore_errors=True)
        return "clone failed"
    if sparse and net.git(["sparse-checkout", "set", "--no-cone", *sparse], cwd=partial, timeout=GIT_TIMEOUT).returncode:
        shutil.rmtree(partial, ignore_errors=True)
        return "sparse checkout failed"
    head = net.git(["rev-parse", "HEAD"], cwd=partial, timeout=60).stdout.strip()
    if head != row["sha256_or_commit"]:
        shutil.rmtree(partial, ignore_errors=True)
        return f"the tag points to {head[:12]}, not to the recorded commit"
    shutil.rmtree(partial / ".git")
    partial.rename(target)
    return ""


def fetch_libraries(folder: Path, records: Path, releases: dict[str, dict[str, str]]) -> None:
    """Download every recorded library release and write which release each year uses to releases.json."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(records / "pytorch_library_files.tsv", encoding="utf8", newline="") as handle:
        files = {(r["distribution"], r["version"]): r for r in csv.DictReader(handle, delimiter="\t")}
    failed = 0
    for distribution, years in sorted(releases.items()):
        for version in sorted(set(years.values())):
            row = files[(distribution, version)]
            target = folder / f"{distribution}@{version}"
            if target.exists():
                continue
            try:
                if row["kind"] == "pypi":
                    problem = _download_pypi(row, target)
                else:
                    sparse = ["/torch/nn/**", "/torch/functional.py"] if distribution == "torch" else None
                    problem = _download_git(row, sparse, target)
            except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError) as error:
                problem = f"download failed ({error})"
            if problem:
                failed += 1
                logger.error("%s %s: %s, skipped", distribution, version, problem)
    (folder / "releases.json").write_text(json.dumps(releases, indent=1, sort_keys=True))
    logger.info("libraries: %d distributions, %d releases not downloaded", len(releases), failed)
