"""Build a Lean project with the toolchain and the Mathlib cache it pins; where Lake puts what it builds.

Paper: Methods, "Samples of AI and human main theorems": a human project is measured at its census commit, built in a temporary
copy of the checkout with the Lean version it pins and the official build cache of the Mathlib version it pins.
"""

import fcntl
import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from ctd.measure.lean.export import check_on_path, lean_info
from ctd.measure.lean.ilean import module_name
from ctd.measure.lean.syntax import parse_imports
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

GIT = ["git", "-c", "safe.directory=*"]
SAFE_GIT = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*"}  # for Lake's git calls
SKIPPED_DIRECTORIES = {".lake", "lake-packages", "build", ".git", ".github"}
MATHLIB, RELEASE = Path("mathlib/mathlib4"), Path("openai/math")  # checkouts below ``Workdir.lean``


def git(directory: Path, *arguments: str, check: bool = True) -> str:
    command = [*GIT, "-C", str(directory), *arguments]
    return subprocess.run(command, capture_output=True, text=True, errors="replace", check=check).stdout


def pinned_version(checkout: Path, commit: str, directory: str) -> dict[str, str]:
    """The toolchain a project pins at ``commit`` and the commit's date in UTC, read from the checkout's history."""
    pinned = git(checkout, "show", f"{commit}:{(Path(directory) / 'lean-toolchain').as_posix()}").strip()
    date = datetime.fromtimestamp(int(git(checkout, "log", "-1", "--format=%ct", commit)), UTC).strftime("%Y-%m-%d")
    return {"commit": commit, "toolchain": pinned, "version_date": date}


@contextmanager
def toolchain(work: Workdir, pinned: str) -> Iterator[None]:
    """Put ``pinned`` (from ``ctd.fetch toolchains``) first on the path for the block; else the Lean on the path must be it."""
    bin_dir, saved = work.lean / "toolchains" / pinned.split(":", 1)[-1] / "bin", os.environ["PATH"]
    if (bin_dir / "lean").exists():
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{saved}"
    else:
        check_on_path(pinned)
    try:
        yield
    finally:
        os.environ["PATH"] = saved


def library_directory(package: Path) -> Path:
    """Where Lake puts a package's .olean/.ilean: ``.lake/build/lib/lean`` (Lean 4.17 on), ``.lake/build/lib``, ``build/lib``."""
    candidates = [package / ".lake/build/lib/lean", package / ".lake/build/lib", package / "build/lib"]
    return next((c for c in candidates if c.is_dir()), candidates[1])


def library_roots(project: Path) -> list[tuple[Path, Path]]:
    """(.olean/.ilean directory, source directory) of the Lean on the path, of the project's packages, and of the project."""
    prefix = Path(lean_info("--print-prefix").strip())
    packages = sorted([*(project / ".lake" / "packages").glob("*"), *(project / "lake-packages").glob("*")])
    return [(prefix / "lib" / "lean", prefix / "src" / "lean"), *((library_directory(d), d) for d in [*packages, project])]


def lake(command: list[str], project: Path, **options: Any) -> subprocess.CompletedProcess[str]:
    """Run a Lake command; when a dependency cannot be fetched (the host answers with an error), twice more a minute later."""
    run = partial(subprocess.run, command, cwd=project, capture_output=True, text=True, check=False, **options)
    done = run()
    for attempt in (1, 2):
        if done.returncode == 0 or "external command 'git'" not in done.stdout + done.stderr:
            break
        logger.warning("%s: a dependency could not be fetched (attempt %d of 3)", " ".join(command[:3]), attempt)
        time.sleep(60)
        done = run()
    return done


def manifest(project: Path) -> tuple[Path, list[dict[str, str]]]:
    """Packages directory and dependencies (package, url, rev, type) of the project's ``lake-manifest.json``; none without."""
    file = project / "lake-manifest.json"
    data = json.loads(file.read_text()) if file.exists() else {}
    rows = []
    for x in data.get("packages", []):
        # manifests up to version 6 nest each package under its type: {"git": {"name", "url", "rev"}}
        nested = len(x) == 1 and isinstance(next(iter(x.values())), dict)
        kind, entry = next(iter(x.items())) if nested else (x.get("type", ""), x)
        rows.append({"package": entry["name"], "url": entry.get("url", ""), "rev": entry.get("rev", ""), "type": kind})
    return project / data.get("packagesDir", ".lake/packages"), rows


def _head(directory: Path) -> str:
    return git(directory, "rev-parse", "HEAD", check=False).strip()


def prepare(project: Path, work: Workdir) -> dict[str, str]:
    """Put each git dependency at the commit the manifest names, fetched by hash (a commit on no branch any more cannot be
    cloned but can be fetched) so that Lake clones nothing; fetch the official Mathlib cache. Returns Lake's environment."""
    packages, dependencies = manifest(project)
    for row in dependencies:
        directory = packages / row["package"]
        if row["type"] != "git" or _head(directory) == row["rev"]:
            continue
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / ".git").exists():
            git(directory, "init", "-q", check=False)
            git(directory, "remote", "add", "origin", row["url"], check=False)
        git(directory, "fetch", "-q", "origin", row["rev"], check=False)
        # Lake finds a package's release (ProofWidgets: its prebuilt JavaScript) by the tag at the commit: tags come too
        git(directory, "fetch", "-q", "--tags", "origin", check=False)
        git(directory, "-c", "advice.detachedHead=false", "checkout", "-q", row["rev"], check=False)
        if _head(directory) != row["rev"]:
            logger.error("dependency %s is not at %s", row["package"], row["rev"][:12])
    cache = work.lean / "mathlib" / "cache"
    env = {**os.environ, "MATHLIB_CACHE_DIR": str(cache), **SAFE_GIT}
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / ".get.lock", "w") as lock:  # the cache tool keeps a temporary file in the cache: fetches take turns
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(["lake", "exe", "cache", "get"], cwd=project, env=env, check=False)
    return env


def build_directory(project: Path) -> Path:
    """Where Lake builds the project's own modules: the first ``lake env`` library path entry of neither a package nor Lean."""
    done = lake(["lake", "env", "printenv", "LEAN_PATH"], project)
    path = done.stdout.strip() if done.returncode == 0 else ""
    prefix = Path(lean_info("--print-prefix").strip()).resolve()
    for entry in path.split(":"):
        if entry:
            directory = (project / entry).resolve()
            if "packages" not in entry and directory != prefix and prefix not in directory.parents:
                return directory
    raise RuntimeError(f"no build directory of the project in the library path {path!r}")


def build_rest(project: Path, library: Path) -> None:
    """Compile the files the default target leaves out, in import order (Lake first builds what they import from packages)."""
    files: dict[str, Path] = {}
    for directory, children, names in os.walk(project):
        children[:] = [d for d in children if d not in SKIPPED_DIRECTORIES]
        lean = [Path(directory) / n for n in names if n.endswith(".lean") and n != "lakefile.lean"]
        files |= {module_name(f, project): f for f in lean}

    def have(module: str) -> bool:
        return (library / f"{module.replace('.', '/')}.olean").exists()

    todo = {m for m in files if not have(m)}
    imported = {m: set(parse_imports(files[m].read_text(encoding="utf-8", errors="replace"))) for m in todo}
    if external := sorted(set().union(*imported.values()) - files.keys()):
        status = lake(["lake", "build", *external], project).returncode
        logger.info("lake build of %d imported modules of other packages: exit %d", len(external), status)
    while ready := sorted(m for m in todo if all(have(i) for i in imported[m] & files.keys())):
        for module in ready:
            target = library / module.replace(".", "/")
            target.parent.mkdir(parents=True, exist_ok=True)
            source, out = str(files[module]), ["-o", f"{target}.olean", "-i", f"{target}.ilean"]
            done = lake(["lake", "env", "lean", f"--root={project}", *out, source], project, timeout=1800)
            if done.returncode:
                logger.warning("%s did not compile: %s", module, (done.stdout + done.stderr)[-900:])
            todo.discard(module)


def build(project: Path, work: Workdir) -> tuple[Path, list[str], int]:
    """Build the default targets and the files they leave out: (build directory, compiled modules, ``lake build`` status)."""
    status = lake(["lake", "build"], project, env=prepare(project, work)).returncode
    packages, dependencies = manifest(project)
    for row in dependencies:
        if (head := _head(packages / row["package"])) != row["rev"]:
            logger.error("dependency %s is at %s after the build, not %s", row["package"], head[:12], row["rev"][:12])
    library = build_directory(project)
    library.mkdir(parents=True, exist_ok=True)
    build_rest(project, library)
    return library, sorted(module_name(f, library) for f in library.rglob("*.olean")), status


def copy_checkout(checkout: Path, target: Path, directory: str) -> Path:
    """A copy of the checkout without git data and build; returns its Lake project (census ``project_directory``)."""
    shutil.copytree(checkout, target, ignore=shutil.ignore_patterns(".git", ".lake"), dirs_exist_ok=True)
    if not ((project := target / directory) / "lean-toolchain").exists() or not any(project.glob("lakefile.*")):
        raise FileNotFoundError(f"no Lake project in {project}")
    return project
