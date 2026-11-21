"""Download the Lean originals named in data/records/sources.toml and census.tsv.

Paper: Methods, "Data". Mathlib is cloned with its whole history (the introducing commit and the authors of every
declaration are read from it) and its official build cache is fetched; the OpenAI release and each census project are
checked out at the recorded commit; Mathlib's pull requests are those numbered in mathlib_pull_requests.tsv, read from the GitHub
API (token in ``GITHUB_TOKEN``).
A download that fails is logged and skipped.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tomllib
import urllib.request
from pathlib import Path

import pandas as pd
import requests

from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

GIT = ["git", "-c", "safe.directory=*"]
GRAPHQL = "https://api.github.com/graphql"
BATCH = 40  # pull requests asked for in one request
FIELDS = """number title createdAt closedAt mergedAt state isDraft additions deletions changedFiles author{login}
 labels(first:20){nodes{name}} reviews(first:30){nodes{author{login} state submittedAt}}"""


def sources(work: Workdir) -> dict:
    return tomllib.loads((work.records / "sources.toml").read_text())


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


def toolchains(work: Workdir, only: list[str] | None = None) -> None:
    """Every toolchain of lean_toolchains.tsv (with ``only``, those the given census projects pin), downloaded from its release
    and checked against the recorded lean4 commit."""
    rows = pd.read_csv(work.records / "lean_toolchains.tsv", sep="\t", dtype=str)
    if only:
        census = pd.read_csv(work.records / "census.tsv", sep="\t", dtype=str, keep_default_na=False)
        rows = rows[rows.toolchain.isin(set(census.lean_toolchain[census.repo.isin(only)]))]
    base = work.downloads / "lean" / "toolchains"
    base.mkdir(parents=True, exist_ok=True)
    for repository, tag, commit in zip(rows.repository, rows.tag, rows.commit, strict=True):
        target = base / tag
        if (target / "bin" / "lean").exists():
            continue
        version = tag[1:] if tag.startswith("v") else "4.0.0-" + tag
        partial = base / (tag + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir()
        try:
            archive = partial / "lean.tar.zst"
            urllib.request.urlretrieve(RELEASE.format(repository=repository.rsplit("/", 1)[1], tag=tag, version=version), archive)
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
    s = sources(work)["mathlib"]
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
    s = sources(work)["openai"]
    base = work.downloads / "lean" / "openai"
    base.mkdir(parents=True, exist_ok=True)
    checkout(s["repository"] + ".git", s["commit"], base / "math", work_tree=False)


def projects(work: Workdir, only: list[str] | None = None) -> None:
    census = pd.read_csv(work.records / "census.tsv", sep="\t", dtype=str, keep_default_na=False)
    census = census[census["commit"] != ""]
    if only:
        census = census[census.repo.isin(only)]
    base = work.downloads / "lean" / "projects"
    base.mkdir(parents=True, exist_ok=True)
    for repo, commit in zip(census.repo, census["commit"], strict=True):
        checkout(f"https://github.com/{repo}.git", commit, base / repo.replace("/", "__"))


def pull_requests(work: Workdir) -> None:
    """The pull requests listed in data/records/mathlib_pull_requests.tsv, read from the GitHub API by number."""
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        logger.error("GITHUB_TOKEN is not set; pull requests not downloaded")
        return
    repository = sources(work)["mathlib_pull_requests"]["repository"]
    owner, name = repository.split("/")
    numbers = pd.read_csv(work.records / "mathlib_pull_requests.tsv", sep="\t").number.tolist()
    found: list[dict] = []
    for start in range(0, len(numbers), BATCH):
        chunk = numbers[start : start + BATCH]
        body = "".join(f"p{n}:pullRequest(number:{n}){{...F}}" for n in chunk)
        query = f'fragment F on PullRequest{{{FIELDS}}} query{{repository(owner:"{owner}",name:"{name}"){{{body}}}}}'
        try:
            reply = requests.post(
                GRAPHQL, json={"query": query}, headers={"Authorization": f"Bearer {token}"}, timeout=180
            ).json()
            if "errors" in reply and "data" not in reply:
                raise RuntimeError(reply["errors"])
            found += [node for node in reply["data"]["repository"].values() if node]
        except (requests.RequestException, RuntimeError, KeyError, ValueError) as error:
            logger.error("pull requests %d to %d not downloaded: %s", chunk[0], chunk[-1], error)
    target = work.downloads / "lean" / "mathlib" / "pull_requests.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(found))
    logger.info("%d of %d pull requests", len(found), len(numbers))
