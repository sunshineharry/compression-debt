"""Download the Lean originals named in data/records/sources.toml and census.tsv.

Paper: Methods, "Data". Mathlib is cloned with its whole history (the introducing commit and the authors of every
declaration are read from it) and its official build cache is fetched; the OpenAI release and each census project are
checked out at the recorded commit; Mathlib's pull requests come from the GitHub API (token in ``GITHUB_TOKEN``).
A download that fails is logged and skipped.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import subprocess
import tomllib
from pathlib import Path

import pandas as pd
import requests

from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

GIT = ["git", "-c", "safe.directory=*"]
GRAPHQL = "https://api.github.com/graphql"
WINDOW_DAYS = 3  # pull requests are listed in windows of created dates so that each search returns in full
QUERY = """query($q:String!,$c:String){search(query:$q,type:ISSUE,first:50,after:$c){issueCount pageInfo{hasNextPage endCursor}
 nodes{... on PullRequest{number title createdAt closedAt mergedAt state isDraft additions deletions changedFiles author{login}
 labels(first:20){nodes{name}} reviews(first:30){nodes{author{login} state submittedAt}}}}}}"""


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


def _search(token: str, query: str) -> list[dict]:
    nodes, cursor = [], None
    while True:
        r = requests.post(
            GRAPHQL,
            json={"query": QUERY, "variables": {"q": query, "c": cursor}},
            headers={"Authorization": f"Bearer {token}"},
            timeout=180,
        )
        r.raise_for_status()
        body = r.json()
        if "errors" in body:
            raise RuntimeError(body["errors"])
        page = body["data"]["search"]
        nodes += [n for n in page["nodes"] if n]
        if not page["pageInfo"]["hasNextPage"]:
            return nodes
        cursor = page["pageInfo"]["endCursor"]


def pull_requests(work: Workdir) -> None:
    """Pull requests created since 2025-01-01 up to the retrieval date, open older ones, and every one with the AI label."""
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        logger.error("GITHUB_TOKEN is not set; pull requests not downloaded")
        return
    s = sources(work)["mathlib_pull_requests"]
    repo = f"repo:{s['repository']} is:pr"
    queries = [f"{repo} label:{s['ai_label']}", f"{repo} is:open created:<2025-01-01"]
    day, end = dt.date(2025, 1, 1), dt.date.fromisoformat(s["retrieved"])
    while day <= end:
        queries.append(f"{repo} created:{day}..{day + dt.timedelta(days=WINDOW_DAYS - 1)}")
        day += dt.timedelta(days=WINDOW_DAYS)
    found: dict[int, dict] = {}
    for q in queries:
        try:
            for node in _search(token, q):
                found[node["number"]] = node
        except (requests.RequestException, RuntimeError) as error:
            logger.error("pull request search failed for %s: %s", q, error)
    target = work.downloads / "lean" / "mathlib" / "pull_requests.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(list(found.values())))
    logger.info("%d pull requests", len(found))
