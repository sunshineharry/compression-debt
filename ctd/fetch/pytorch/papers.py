"""Find the GitHub repository that a CVF paper gives as its own code, and download it at the measured commit.

Paper: Supplementary Information, computer vision, "Sample". The paper's PDF is read up to its references; of the
GitHub links in the text the one that reads as the authors' own code is taken (pick). The repository is cloned with
only its Python files and README, at the commit that conferences.code_cutoff names. Nothing of a repository is executed.
"""

from __future__ import annotations

import html
import json
import logging
import re
import shutil
import subprocess
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ctd.fetch.pytorch import conferences, net

logger = logging.getLogger(__name__)

CVF = "https://openaccess.thecvf.com"
WORKERS = 6
HITS_PER_PAPER = 12
MIN_PICK_SCORE = -1.0  # candidates scoring below this are no paper's own code
PDF_TEXT_TIMEOUT = 120
CLONE_TIMEOUT = 240
CHECKOUT_TIMEOUT = 300
GITHUB_LINK = re.compile(r"github\s*\.\s*com\s*/\s*([\w.-]+)\s*/\s*([\w.-]+)", re.I)
# Sentences of a paper that say the code is the authors' own.
SELF_WORDS = re.compile(
    r"\b(our|we|code|codes|source|implementation|implementations|available|released|release|official"
    r"|open[- ]?source|project page|repository|publicly)\b",
    re.I,
)
OUR_CODE = re.compile(
    r"\b(our|we)\b.{0,80}\b(code|implementation|model|source|repository)"
    r"|\b(code|implementation)s?\b.{0,60}\b(available|released|found|at|here)\b",
    re.I,
)
# Owners of widely used code that a paper links as a dependency, not as its own.
THIRD_PARTY_OWNERS = {
    "pytorch", "tensorflow", "huggingface", "openai", "keras-team", "open-mmlab", "facebookresearch",
    "google-research", "google", "nvidia", "microsoft", "nvlabs", "ultralytics", "rwightman", "lucidrains",
    "matterport", "opencv", "colmap", "cocodataset", "mseitzer", "richzhang", "junyanz", "tensorpack",
    "openvinotoolkit", "unslothai", "ggml-org", "ollama",
}  # fmt: skip
GITHUB_PAGES = {"topics", "features", "pulls", "orgs", "marketplace", "settings", "sponsors"}
TITLE_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "for",
        "and",
        "in",
        "on",
        "with",
        "via",
        "to",
        "from",
        "by",
        "using",
        "towards",
        "toward",
        "learning",
        "based",
        "deep",
        "network",
        "networks",
        "neural",
        "model",
        "models",
        "image",
        "images",
        "video",
        "videos",
        "at",
        "is",
        "are",
        "as",
    }
)
README_CHARACTERS = 6000
# Sparse checkout: all that the measurement reads.
SPARSE_PATTERNS = ["/**/*.py", "/*.py", "/README*", "/readme*"]
# Clone failures that retrying cannot fix: the repository is gone or private.
GONE = re.compile(r"not found|could not read Username|Authentication failed|403|451", re.I)
FINAL_STATES = {"ok", "no-link", "no-commit-by-cutoff", "clone-fail:gone"}


@dataclass(frozen=True, slots=True)
class Listing:
    conference: str
    page: str  # the paper's page on CVF, its identity
    pdf: str
    title: str
    authors: list[str]


@dataclass(slots=True)
class Paper:
    """One row of papers.jsonl. ``state`` is ok, no-link, no-commit-by-cutoff, pdf-fail or a clone failure."""

    conference: str
    start: str
    page: str
    title: str
    state: str
    repository: str = ""
    score: float = 0.0
    commit: str = ""
    overlap: float = 0.0  # share of the title's words that the README repeats
    why: list[str] = field(default_factory=list)


def read_listing(conference: str) -> list[Listing]:
    """Every paper of a conference with its page, PDF and authors, from the CVF programme page."""
    name = conferences.page_name(conference)
    text = net.get(f"{CVF}/{name}?day=all").decode("utf8", "ignore")
    if 'class="ptitle"' not in text:
        index = net.get(f"{CVF}/{name}").decode("utf8", "ignore")
        days = sorted(set(re.findall(r"day=([\d-]{10})", index)))
        text = "".join(net.get(f"{CVF}/{name}?day={d}").decode("utf8", "ignore") for d in days)
    out = []
    for block in re.split(r'<dt class="ptitle">', text)[1:]:
        link = re.search(r'<a href="([^"]+)">(.*?)</a>', block, re.S)
        if not link:
            continue
        authors = [html.unescape(a) for a in re.findall(r'name="query_author" value="([^"]+)"', block)]
        pdf = re.search(r'href="([^"]+_paper\.pdf)"', block)
        page = link.group(1)
        url = pdf.group(1) if pdf else page.replace("/html/", "/papers/").replace("_paper.html", "_paper.pdf")
        url = url if url.startswith("http") else CVF + "/" + url.lstrip("/").replace("../", "")
        out.append(Listing(conference, page, url, html.unescape(link.group(2)).strip(), authors))
    return out


@dataclass(frozen=True, slots=True)
class Link:
    owner: str
    name: str
    context: str  # the text around the link


def github_links(pdf: bytes) -> list[Link]:
    """GitHub links in the body of a paper (before its references), with the text around each."""
    text = subprocess.run(
        ["pdftotext", "-q", "-", "-"], input=pdf, capture_output=True, timeout=PDF_TEXT_TIMEOUT, check=False
    ).stdout.decode("utf8", "ignore")
    cut = max(text.rfind("References"), text.rfind("REFERENCES"))
    body = re.sub(r"-\n", "", text[:cut] if cut > len(text) * 0.3 else text)
    links = []
    for m in GITHUB_LINK.finditer(body):
        context = re.sub(r"\s+", " ", body[max(0, m.start() - 140) : m.end() + 60])
        links.append(Link(m.group(1), m.group(2).rstrip("."), context))
    return links[:HITS_PER_PAPER]


def _words(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z0-9]+", text)}


def pick(links: list[Link], title: str, authors: list[str]) -> tuple[str, str, float] | None:
    """The link that reads as the paper's own code: (owner, name, score), or None.

    A link scores for sentences that call the code ours or available, a repository name that appears in the title,
    and an owner that is an author; it loses for owners of widely used third-party code and for later positions.
    """
    title_words = _words(title) - TITLE_STOP_WORDS
    squeezed_title = title.lower().replace("-", "").replace(" ", "")
    surnames = {a.split()[-1].lower() for a in authors if a.split()}
    scored = []
    for position, link in enumerate(links):
        owner, name, context = link.owner, link.name, link.context
        if owner.lower() in GITHUB_PAGES:
            continue
        score = 0.0
        if SELF_WORDS.search(context):
            score += 2
        if OUR_CODE.search(context):
            score += 3
        if _words(name) & title_words:
            score += 3
        if name.lower().replace("-", "").replace("_", "") in squeezed_title:
            score += 3
        if owner.lower() in surnames or any(s in owner.lower() for s in surnames if len(s) > 3):
            score += 2
        if owner.lower() in THIRD_PARTY_OWNERS:
            score -= 3
        score -= 0.2 * position
        scored.append((score, position, owner, name))
    scored = [x for x in scored if x[0] > MIN_PICK_SCORE]
    if not scored:
        return None
    best = min(scored, key=lambda x: (-x[0], x[1]))
    return best[2], best[3], round(best[0], 2)


def clone_at_cutoff(owner: str, name: str, cutoff: str, target: Path) -> tuple[str, str, str]:
    """Clone into ``target`` at the last commit before the cutoff date: (state, commit, git's complaint)."""
    shutil.rmtree(target, ignore_errors=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{owner}/{name}.git"
    clone = ["clone", "-q", "--filter=blob:none", "--no-checkout", "--sparse", url, str(target)]
    done = net.git(clone, timeout=CLONE_TIMEOUT)
    if done.returncode:
        shutil.rmtree(target, ignore_errors=True)
        time.sleep(net.RETRY_WAIT_SECONDS)
        done = net.git(clone, timeout=CLONE_TIMEOUT)
    if done.returncode:
        shutil.rmtree(target, ignore_errors=True)
        gone = GONE.search(done.stderr or "")
        return ("clone-fail:gone" if gone else "clone-fail:net"), "", (done.stderr or "")[:120]
    commit = net.git(["rev-list", "-1", f"--before={cutoff} 23:59:59", "HEAD"], cwd=target, timeout=60).stdout.strip()
    if not commit:
        shutil.rmtree(target, ignore_errors=True)
        return "no-commit-by-cutoff", "", ""
    net.git(["sparse-checkout", "set", "--no-cone", *SPARSE_PATTERNS], cwd=target, timeout=60)
    checkout = net.git(["checkout", "-q", commit], cwd=target, timeout=CHECKOUT_TIMEOUT)
    if checkout.returncode:
        shutil.rmtree(target, ignore_errors=True)
        return "checkout-fail", "", (checkout.stderr or "")[:120]
    return "ok", commit, ""


def title_overlap(title: str, repository: Path) -> float:
    """Share of the title's words that appear in the first part of the repository's README."""
    readme = ""
    for entry in sorted(repository.iterdir()):
        if entry.name.lower().startswith("readme") and entry.is_file():
            readme = entry.read_text(encoding="utf8", errors="ignore")
            break
    words = _words(title) - TITLE_STOP_WORDS
    return round(len(words & _words(readme[:README_CHARACTERS])) / max(1, len(words)), 3)


def process(listing: Listing, repos: Path) -> Paper:
    """Read the paper, pick its code, download it. Every failure is a state of the row, not an exception."""
    paper = Paper(listing.conference, conferences.START[listing.conference].isoformat(), listing.page, listing.title, "")
    try:
        links = github_links(net.get(listing.pdf))
    except (OSError, subprocess.TimeoutExpired) as error:
        paper.state = "pdf-fail"
        paper.why.append(repr(error)[:120])
        return paper
    chosen = pick(links, listing.title, listing.authors)
    if chosen is None:
        paper.state = "no-link"
        return paper
    owner, name, paper.score = chosen
    paper.repository = f"{owner}/{name}"
    cutoff = conferences.code_cutoff(listing.conference).isoformat()
    target = repos / conferences.page_name(listing.conference) / owner / name
    try:
        paper.state, paper.commit, why = clone_at_cutoff(owner, name, cutoff, target)
    except subprocess.TimeoutExpired:
        shutil.rmtree(target, ignore_errors=True)
        paper.state, why = "clone-fail:net", "timeout"
    if why:
        paper.why.append(why)
    if paper.state == "ok":
        paper.overlap = title_overlap(listing.title, target)
    return paper


def read_manifest(path: Path) -> dict[str, Paper]:
    """The last row of every paper in papers.jsonl."""
    rows: dict[str, Paper] = {}
    if path.exists():
        with open(path, encoding="utf8") as handle:
            for line in handle:
                row = Paper(**json.loads(line))
                rows[row.page] = row
    return rows


def fetch_papers(folder: Path, selected: Iterable[str]) -> None:
    """Download the code of every paper of the given conferences that has no final row in papers.jsonl yet."""
    repos = folder / "repos"
    manifest = folder / "papers.jsonl"
    done = {page for page, row in read_manifest(manifest).items() if row.state in FINAL_STATES}
    for conference in selected:
        todo = [p for p in read_listing(conference) if p.page not in done]
        logger.info("%s: %d papers to read", conference, len(todo))
        counts: dict[str, int] = {}
        with ThreadPoolExecutor(WORKERS) as pool, open(manifest, "a", encoding="utf8", buffering=1) as out:
            for paper in pool.map(lambda p: process(p, repos), todo):
                out.write(json.dumps(asdict(paper), ensure_ascii=False) + "\n")
                counts[paper.state] = counts.get(paper.state, 0) + 1
                if paper.state not in ("ok", "no-link"):
                    logger.warning("%s: %s %s", paper.repository or paper.page, paper.state, "; ".join(paper.why))
        logger.info("%s: %s", conference, ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
