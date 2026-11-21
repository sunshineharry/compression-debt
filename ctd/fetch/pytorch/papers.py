"""Download the code of the papers of the computer-vision sample at the commits recorded in data/records/cv_repos.tsv.

Paper: Supplementary Information, computer vision, "Sample". Each row of the record names a paper's repository and the commit
that is measured. How the rows were chosen is written in sources.toml (the repository is the one a paper's PDF gives as its own
code; the commit is the last one up to the code window after the conference starts); the download does not repeat that choice.
A repository is cloned with only its Python files and README. Nothing of a repository is executed.
"""

from __future__ import annotations

import csv
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ctd.fetch.pytorch import net

logger = logging.getLogger(__name__)

WORKERS = 6
CLONE_TIMEOUT = 240
CHECKOUT_TIMEOUT = 300
# Sparse checkout: all that the measurement reads.
SPARSE_PATTERNS = ["/**/*.py", "/*.py", "/README*", "/readme*"]


def read_records(records: Path) -> list[dict[str, str]]:
    """The rows of cv_repos.tsv: conference, year, paper, repository, commit, comparison_group."""
    with open(records / "cv_repos.tsv", encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def directory(folder: Path, row: dict[str, str]) -> Path:
    """Where a paper's code is kept: repos/<conference><year>/<owner>/<name>."""
    owner, name = row["repository"].split("/")
    return folder / "repos" / f"{row['conference']}{row['year']}" / owner / name


def _head(target: Path) -> str:
    done = net.git(["rev-parse", "HEAD"], cwd=target, timeout=60)
    return done.stdout.strip() if done.returncode == 0 else ""


def clone_at(repository: str, commit: str, target: Path) -> str:
    """Clone into ``target`` and check out ``commit``; "" if it worked, else what went wrong."""
    if (target / ".git").exists() and _head(target) == commit:
        return ""
    shutil.rmtree(target, ignore_errors=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    clone = [
        "clone",
        "-q",
        "--filter=blob:none",
        "--no-checkout",
        "--sparse",
        f"https://github.com/{repository}.git",
        str(target),
    ]
    done = net.git(clone, timeout=CLONE_TIMEOUT)
    if done.returncode:
        shutil.rmtree(target, ignore_errors=True)
        return "clone failed: " + (done.stderr or "")[:120]
    net.git(["sparse-checkout", "set", "--no-cone", *SPARSE_PATTERNS], cwd=target, timeout=60)
    checkout = net.git(["checkout", "-q", commit], cwd=target, timeout=CHECKOUT_TIMEOUT)
    if checkout.returncode or _head(target) != commit:
        shutil.rmtree(target, ignore_errors=True)
        return "checkout failed: " + (checkout.stderr or "")[:120]
    return ""


def fetch_papers(folder: Path, records: Path) -> None:
    """Download every repository of cv_repos.tsv that is not on disk at its commit; failures are logged and skipped."""
    rows = read_records(records)
    failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for row, problem in zip(
            rows, pool.map(lambda r: clone_at(r["repository"], r["commit"], directory(folder, r)), rows), strict=True
        ):
            if problem:
                failed += 1
                logger.warning("%s %s %s: %s", row["conference"], row["year"], row["repository"], problem)
    logger.info("papers: %d repositories, %d not downloaded", len(rows), failed)
