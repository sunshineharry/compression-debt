"""Download the Lean originals that the records name, each at its recorded commit (toolchains checked against theirs).

Paper: Methods, "Samples of AI and human main theorems". A target that fails is logged, the others go on, the step raises."""

import logging
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from ctd import records
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

GIT = ["git", "-c", "safe.directory=*"]
RELEASE = "https://github.com/leanprover/{repository}/releases/download/{tag}/lean-{version}-linux.tar.zst"


def checkout(url: str, commit: str, target: Path, work_tree: bool = True) -> bool:
    """Clone (or reuse) a repository at ``commit``; False if it cannot be had. Without work tree: objects only, commit checked."""
    try:
        if not target.exists():
            clone = ["clone", "-q", *([] if work_tree else ["--no-checkout"]), url, str(target)]
            subprocess.run([*GIT, *clone], check=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        at = ["-c", "advice.detachedHead=false", "checkout", "-q", commit] if work_tree else ["update-ref", "HEAD", commit]
        subprocess.run([*GIT, "-C", str(target), *at], check=True)
        return True
    except subprocess.CalledProcessError as error:
        logger.error("cannot check out %s at %s: %s", url, commit, error)
        return False


def _project_toolchains(work: Workdir, only: list[str], failed: list[str]) -> set[str]:
    """The toolchains the given census projects pin at their measured commits, read from their downloaded checkouts."""
    census, pinned = records.measured_projects(work), set()
    for repo, commit, directory in zip(census["repo"], census["commit"], census["project_directory"], strict=True):
        if repo in only:
            file = (Path(directory) / "lean-toolchain").as_posix()
            show = [*GIT, "-C", str(work.project_checkout(repo)), "show", f"{commit}:{file}"]
            if (done := subprocess.run(show, capture_output=True, text=True, check=False)).returncode == 0:
                pinned.add(done.stdout.strip())
            else:
                logger.error("%s: no lean-toolchain at %s (download the project first)", repo, commit[:12])
                failed.append(repo)
    return pinned


def _download(base: Path, toolchain: str, commit: str) -> bool:
    """One toolchain from its release, kept only if ``lean --version`` reports the recorded lean4 commit."""
    tag = toolchain.split(":", 1)[-1]  # leanprover/lean4:<tag>; nightlies are released from lean4-nightly
    if ((target := base / tag) / "bin" / "lean").exists():
        return True
    version, partial = tag[1:] if tag.startswith("v") else f"4.0.0-{tag}", base / f"{tag}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    try:
        url = RELEASE.format(repository="lean4-nightly" if tag.startswith("nightly-") else "lean4", tag=tag, version=version)
        urllib.request.urlretrieve(url, partial / "lean.tar.zst")
        subprocess.run(["tar", "--zstd", "-xf", str(partial / "lean.tar.zst"), "-C", str(partial)], check=True)
        (partial / f"lean-{version}-linux").rename(target)
        reported = subprocess.run([str(target / "bin" / "lean"), "--version"], capture_output=True, text=True, check=True).stdout
        if f"commit {commit[:12]}" in reported:
            return True
        logger.error("toolchain %s reports %s, not the recorded commit %s", tag, reported.strip(), commit[:12])
    except (OSError, subprocess.CalledProcessError) as error:
        logger.error("toolchain %s not downloaded: %s", tag, error)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    shutil.rmtree(target, ignore_errors=True)
    return False


def toolchains(work: Workdir, only: list[str] | None = None, pinned: list[str] | None = None) -> None:
    """Every toolchain of lean_toolchains.tsv; with ``only``, those the given census projects pin; with ``pinned``, those."""
    recorded, failed = records.toolchains(work), []
    wanted = set(pinned or recorded)
    if only:
        found = _project_toolchains(work, only, failed)
        wanted = wanted & found if pinned else found
    for toolchain in sorted(wanted):
        if toolchain not in recorded:
            logger.error("toolchain %s is not in lean_toolchains.tsv", toolchain)
            failed.append(toolchain)
        elif not _download(work.lean / "toolchains", toolchain, recorded[toolchain]):
            failed.append(toolchain)
    if failed:
        raise RuntimeError(f"{len(failed)} targets failed: {failed}")


def mathlib(work: Workdir) -> None:
    """Mathlib at its measured commit, and its build cache fetched with the toolchain it pins (from ``toolchains``)."""
    recorded, target = records.sources(work)["mathlib"], work.lean / "mathlib" / "mathlib4"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not checkout(recorded["repository"], recorded["commit"], target):
        raise RuntimeError(f"Mathlib is not checked out at {recorded['commit']}")
    bin_dir = work.lean / "toolchains" / (target / "lean-toolchain").read_text().strip().split(":", 1)[-1] / "bin"
    # the download folder may belong to another user: Lake's git calls (for this command only) may work in it
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "MATHLIB_CACHE_DIR": str(target.parent / "cache")}
    env |= {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*"}
    if subprocess.run(["lake", "exe", "cache", "get"], cwd=target, env=env, check=False).returncode:
        raise RuntimeError(f"lake exe cache get failed in {target}")


def openai(work: Workdir) -> None:
    """The release's git objects up to its measured and its latest recorded commit."""
    recorded, repository = records.sources(work)["openai"], work.lean / "openai" / "math"
    repository.parent.mkdir(parents=True, exist_ok=True)
    if not checkout(recorded["repository"] + ".git", recorded["commit"], repository, work_tree=False):
        raise RuntimeError(f"the release is not checked out at {recorded['commit']}")
    if subprocess.run([*GIT, "-C", str(repository), "cat-file", "-e", recorded["latest"] + "^{commit}"], check=False).returncode:
        subprocess.run([*GIT, "-C", str(repository), "fetch", "-q", "origin", recorded["latest"]], check=True)


def projects(work: Workdir, only: list[str] | None = None) -> None:
    """The measured census projects (those with a proved main theorem), each at its recorded commit."""
    census = records.measured_projects(work)
    failed = sorted(set(only or ()) - set(census["repo"]))  # names that are not measured projects
    for repo, commit in zip(census["repo"], census["commit"], strict=True):
        if not only or repo in only:
            (target := work.project_checkout(repo)).parent.mkdir(parents=True, exist_ok=True)
            if not checkout(f"https://github.com/{repo}.git", commit, target):
                failed.append(repo)
    if failed:
        raise RuntimeError(f"{len(failed)} targets failed: {failed}")
