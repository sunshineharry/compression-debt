"""Download the Lean originals named in data/records/sources/sources.toml and census.tsv.

Paper: Methods, "Samples of AI and human main theorems". Mathlib is cloned with its whole history (the introducing
commit and the authors of every declaration are read from it) and its official build cache is fetched; the OpenAI
release is cloned with its history up to its latest recorded commit; each measured census project is checked out at the
recorded commit. Mathlib's pull requests are not downloaded: the record mathlib_pull_requests.tsv holds them as they
stood on the day of retrieval. A download that fails is logged and skipped.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

import pandas as pd

from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

GIT = ["git", "-c", "safe.directory=*"]


def checkout(url: str, commit: str, target: Path, work_tree: bool = True) -> bool:
    """Clone (or reuse) a repository and check out ``commit``; False if it cannot be had.

    Without a work tree the repository keeps its objects only (the commit is verified, nothing is written out).
    """
    try:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        if not target.exists():
            clone = ["clone", "-q"] + ([] if work_tree else ["--no-checkout"])
            subprocess.run([*GIT, *clone, url, str(target)], check=True, env=env)
        if work_tree:
            subprocess.run([*GIT, "-C", str(target), "-c", "advice.detachedHead=false", "checkout", "-q", commit], check=True)
        else:
            subprocess.run([*GIT, "-C", str(target), "update-ref", "HEAD", commit], check=True)
        return True
    except subprocess.CalledProcessError as error:
        logger.error("cannot check out %s at %s: %s", url, commit, error)
        return False


RELEASE = "https://github.com/leanprover/{repository}/releases/download/{tag}/lean-{version}-linux.tar.zst"


def project_toolchains(work: Workdir, only: list[str]) -> set[str]:
    """The toolchains the given census projects pin at their measured commits (read from their downloaded checkouts)."""
    census = work.measured_projects()
    census = census[census.repo.isin(only)]
    pinned = set()
    for repo, commit, directory in zip(census.repo, census["commit"], census.project_directory, strict=True):
        file = (Path(directory) / "lean-toolchain").as_posix().removeprefix("./")
        done = subprocess.run(
            [*GIT, "-C", str(work.downloads / "lean" / "projects" / repo.replace("/", "__")), "show", f"{commit}:{file}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode:
            logger.error("%s: no lean-toolchain at %s (download the project first)", repo, commit[:12])
            continue
        pinned.add(done.stdout.strip())
    return pinned


def toolchains(work: Workdir, only: list[str] | None = None, pinned: list[str] | None = None) -> None:
    """Every toolchain of lean_toolchains.tsv, downloaded from its release and checked against the recorded lean4 commit.

    With ``only``, the toolchains the given census projects pin; with ``pinned``, the given toolchains.
    """
    rows = pd.read_csv(work.sources / "lean_toolchains.tsv", sep="\t", dtype=str)
    if pinned:
        rows = rows[rows.toolchain.isin(pinned)]
    if only:
        rows = rows[rows.toolchain.isin(project_toolchains(work, only))]
    base = work.downloads / "lean" / "toolchains"
    base.mkdir(parents=True, exist_ok=True)
    for toolchain, commit in zip(rows.toolchain, rows.commit, strict=True):
        tag = toolchain.split(":", 1)[1]  # leanprover/lean4:<tag>; nightlies are released from lean4-nightly
        repository = "lean4-nightly" if tag.startswith("nightly-") else "lean4"
        target = base / tag
        if (target / "bin" / "lean").exists():
            continue
        version = tag[1:] if tag.startswith("v") else "4.0.0-" + tag
        partial = base / (tag + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir()
        try:
            archive = partial / "lean.tar.zst"
            urllib.request.urlretrieve(RELEASE.format(repository=repository, tag=tag, version=version), archive)
            subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(partial)], check=True)
            archive.unlink()
            (partial / f"lean-{version}-linux").rename(target)
            reported = subprocess.run(
                [str(target / "bin" / "lean"), "--version"], capture_output=True, text=True, check=True
            ).stdout
            if f"commit {commit[:12]}" not in reported:
                shutil.rmtree(target)
                logger.error("toolchain %s reports %s, not the recorded commit %s", tag, reported.strip(), commit[:12])
        except (OSError, subprocess.CalledProcessError) as error:
            logger.error("toolchain %s not downloaded: %s", tag, error)
            shutil.rmtree(target, ignore_errors=True)
        finally:
            shutil.rmtree(partial, ignore_errors=True)


def mathlib(work: Workdir) -> None:
    s = work.recorded()["mathlib"]
    base = work.downloads / "lean" / "mathlib"
    base.mkdir(parents=True, exist_ok=True)
    target = base / "mathlib4"
    if not checkout(s["repository"], s["commit"], target):
        return
    # the download folder may belong to another user: let Lake's git calls (for this command only) work in it
    env = {
        **os.environ,
        "MATHLIB_CACHE_DIR": str(base / "cache"),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": "*",
    }
    done = subprocess.run(["lake", "exe", "cache", "get"], cwd=target, env=env)
    if done.returncode:
        logger.error("lake exe cache get failed in %s", target)


def openai(work: Workdir) -> None:
    s = work.recorded()["openai"]
    base = work.downloads / "lean" / "openai"
    base.mkdir(parents=True, exist_ok=True)
    if checkout(s["repository"] + ".git", s["commit"], base / "math", work_tree=False):
        have = subprocess.run([*GIT, "-C", str(base / "math"), "cat-file", "-e", s["latest"] + "^{commit}"], check=False)
        if have.returncode:
            subprocess.run([*GIT, "-C", str(base / "math"), "fetch", "-q", "origin", s["latest"]], check=True)


def projects(work: Workdir, only: list[str] | None = None) -> None:
    """The measured census projects (those with a proved main theorem), each at its recorded commit."""
    census = work.measured_projects()
    if only:
        census = census[census.repo.isin(only)]
    base = work.downloads / "lean" / "projects"
    base.mkdir(parents=True, exist_ok=True)
    for repo, commit in zip(census.repo, census["commit"], strict=True):
        checkout(f"https://github.com/{repo}.git", commit, base / repo.replace("/", "__"))
