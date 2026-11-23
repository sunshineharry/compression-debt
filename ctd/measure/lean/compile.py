"""Compile a census project with the Lean toolchain and the Mathlib cache it pins, and export its constants.

Paper: Methods, "Samples of AI and human main theorems": each human project is measured at the commit of the census,
built with the version of Lean it pins (downloaded by ``ctd.fetch toolchains`` at the commit recorded for it) and the
official build cache of the version of Mathlib it pins (Mathlib itself is not compiled). The build happens in a
temporary copy of the checkout.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from ctd.measure.lean import export

logger = logging.getLogger(__name__)


def project_directory(checkout: Path, recorded: str) -> Path:
    """The directory of the checkout that holds the Lake project, as census.tsv records it (``project_directory``)."""
    directory = checkout / recorded
    if not (directory / "lean-toolchain").exists() or not any(directory.glob("lakefile.*")):
        raise FileNotFoundError(f"no Lake project in {directory}")
    return directory


def pinned_version(checkout: Path, commit: str, recorded: str) -> dict[str, str]:
    """The toolchain the project pins and the date of the measured commit, read from the checkout's history."""
    git = ["git", "-c", "safe.directory=*", "-C", str(checkout)]
    file = (Path(recorded) / "lean-toolchain").as_posix().removeprefix("./")
    pinned = subprocess.run([*git, "show", f"{commit}:{file}"], capture_output=True, text=True, check=True).stdout.strip()
    date = subprocess.run([*git, "log", "-1", "--format=%cs", commit], capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": commit, "toolchain": pinned, "version_date": date}


@contextmanager
def toolchain(store: Path, pinned: str):
    """Put the pinned toolchain, as ``ctd.fetch toolchains`` downloaded it under ``store``, first on the path for the block."""
    tag = pinned.split(":", 1)[1]
    bin_dir = store / tag / "bin"
    if not (bin_dir / "lean").exists():
        raise RuntimeError(f"toolchain {pinned} is not under {store}: run `python -m ctd.fetch toolchains`")
    saved = os.environ["PATH"]
    os.environ["PATH"] = f"{bin_dir}:{saved}"
    try:
        yield
    finally:
        os.environ["PATH"] = saved


SKIPPED_DIRECTORIES = {".lake", "lake-packages", "build", ".git", ".github"}
IMPORT = re.compile(r"^\s*import\s+(.+)$", re.M)


def source_files(project: Path) -> dict[str, Path]:
    """Every .lean file of the project (not its packages or build directory) by module name: its path below the project."""
    files: dict[str, Path] = {}
    for directory, children, names in os.walk(project):
        children[:] = [d for d in children if d not in SKIPPED_DIRECTORIES]
        for name in names:
            if name.endswith(".lean") and name != "lakefile.lean":
                path = Path(directory) / name
                files[".".join(path.relative_to(project).with_suffix("").parts)] = path
    return files


def compiled_modules(library: Path) -> list[str]:
    """The modules with an .olean in a build directory, sorted."""
    return sorted(".".join(f.relative_to(library).with_suffix("").parts) for f in library.rglob("*.olean"))


def lake(command: list[str], project: Path, env: dict[str, str] | None = None, attempts: int = 3) -> subprocess.CompletedProcess:
    """Run a Lake command; a dependency that cannot be fetched (the host answers with an error) is tried again after a minute."""
    done = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True, check=False)
    for attempt in range(attempts - 1):
        if done.returncode == 0 or "external command 'git'" not in done.stdout + done.stderr:
            break
        logger.warning("%s: a dependency could not be fetched (attempt %d of %d)", " ".join(command[:3]), attempt + 1, attempts)
        time.sleep(60)
        done = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True, check=False)
    return done


def manifest_dependencies(project: Path) -> list[dict[str, str]]:
    """The Lake dependencies the project's own ``lake-manifest.json`` names: package, url, rev (commit) and type.

    A project without a manifest names none: Lake resolves its dependencies when it builds.
    """
    manifest = project / "lake-manifest.json"
    if not manifest.exists():
        return []
    rows = []
    for x in json.loads(manifest.read_text()).get("packages", []):
        # manifests up to version 6 nest each package under its type: {"git": {"name", "url", "rev"}} or {"path": {...}}
        kind, fields = (
            next(iter(x.items())) if len(x) == 1 and isinstance(next(iter(x.values())), dict) else (x.get("type", ""), x)
        )
        rows.append({"package": fields["name"], "url": fields.get("url", ""), "rev": fields.get("rev", ""), "type": kind})
    return rows


def check_dependencies(project: Path, recorded: dict[str, str]) -> list[str]:
    """The packages whose checkout in the project is not at the commit its manifest names for them."""
    differing = []
    for packages in (project / ".lake" / "packages", project / "lake-packages"):
        for package in sorted(packages.glob("*")):
            wanted = recorded.get(package.name)
            if wanted is None:
                continue
            head = subprocess.run(
                ["git", "-c", "safe.directory=*", "-C", str(package), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            if head != wanted:
                differing.append(f"{package.name} is at {head[:12] or 'no commit'}, recorded {wanted[:12]}")
    return differing


def build_directory(project: Path) -> Path:
    """Where Lake builds the project's own modules: the first entry of the library path that Lake sets up (``lake env``) which
    belongs neither to a package nor to the toolchain. Its place depends on the Lake version (``build/lib``,
    ``.lake/build/lib``, ``.lake/build/lib/lean``) and the directory need not exist before the first build."""
    path = subprocess.run(["lake", "env", "printenv", "LEAN_PATH"], cwd=project, capture_output=True, text=True, check=True)
    prefix = Path(subprocess.run(["lean", "--print-prefix"], capture_output=True, text=True, check=True).stdout.strip())
    for entry in path.stdout.strip().split(":"):
        directory = (project / entry).resolve()
        if "packages" not in entry and prefix.resolve() not in directory.parents and directory != prefix.resolve():
            return directory
    raise RuntimeError(f"no build directory of the project in the library path {path.stdout.strip()}")


def _head(directory: Path) -> str:
    done = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def pin_dependencies(project: Path, dependencies: list[dict[str, str]]) -> list[str]:
    """Put every Lake dependency of the project at the commit its manifest names for it before Lake runs.

    A package that is not in the packages directory yet, or at another commit, is fetched by its commit hash and checked out; a
    commit that is on no branch any more cannot be cloned but can be fetched this way. Lake then finds the package at the commit
    its manifest names and clones nothing. Returns the packages that could not be put at their commit.
    """
    manifest = json.loads((project / "lake-manifest.json").read_text()) if (project / "lake-manifest.json").exists() else {}
    packages = project / manifest.get("packagesDir", ".lake/packages")
    problems = []
    for row in dependencies:
        if row["type"] != "git":
            continue
        directory = packages / row["package"]
        if _head(directory) == row["rev"]:
            continue
        git = ["git", "-c", "safe.directory=*", "-C", str(directory)]
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / ".git").exists():
            subprocess.run([*git, "init", "-q"], capture_output=True, check=False)
            subprocess.run([*git, "remote", "add", "origin", row["url"]], capture_output=True, check=False)
        fetched = subprocess.run([*git, "fetch", "-q", "origin", row["rev"]], capture_output=True, check=False)
        # Lake finds the release of a package (ProofWidgets: its prebuilt JavaScript) by the tag at the commit: the tags come too
        subprocess.run([*git, "fetch", "-q", "--tags", "origin"], capture_output=True, check=False)
        if fetched.returncode == 0:
            subprocess.run(
                [*git, "-c", "advice.detachedHead=false", "checkout", "-q", row["rev"]], capture_output=True, check=False
            )
        if _head(directory) != row["rev"]:
            problems.append(f"{row['package']} not at {row['rev'][:12]}")
    return problems


def prepare(project: Path, cache: Path, dependencies: list[dict[str, str]]) -> dict[str, str]:
    """Put the dependencies at their commits and fetch the official Mathlib cache; returns the environment for Lake."""
    env = {
        **os.environ,
        "MATHLIB_CACHE_DIR": str(cache),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": "*",
    }
    for problem in pin_dependencies(project, dependencies):
        logger.error("dependency %s", problem)
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / ".get.lock", "w") as lock:
        # The cache tool keeps a temporary file in the cache directory: two runs fetching into one directory at the same time
        # delete each other's file and both fail. The files themselves stay shared, only the fetching takes turns.
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(["lake", "exe", "cache", "get"], cwd=project, env=env, check=False)
    return env


def build(project: Path, cache: Path, dependencies: list[dict[str, str]]) -> int:
    """Prepare the project and run its default build; returns lake's exit status.

    A build can fail on parts that are not Lean libraries (a C library of a dependency, an executable); the Lean modules
    that did compile have their .ilean files, and those are the ones measured.
    """
    return lake(["lake", "build"], project, prepare(project, cache, dependencies)).returncode


def build_rest(project: Path, library: Path) -> None:
    """Compile the files the default target leaves out, in import order, into the same build directory.

    The default target can miss files (a library with explicit roots, a template library). First the modules of other
    packages that these files import and that have no .olean yet (the official cache of an old Mathlib is gone) are built by
    Lake; then every file whose imports are ready is compiled with ``lean -o -i``, until no more progress is made.
    """
    files = source_files(project)

    def have(module: str) -> bool:
        return (library / (module.replace(".", "/") + ".olean")).exists()

    todo = {m for m in files if not have(m)}
    heads = {m: re.sub(r"/-.*?-/", "", files[m].read_text(encoding="utf-8", errors="replace")[:20000], flags=re.S) for m in todo}
    imported = {m: {x for line in IMPORT.findall(heads[m]) for x in line.split()} for m in todo}
    external = sorted({x for names in imported.values() for x in names} - set(files))
    if external:
        built = lake(["lake", "build", *external], project)
        logger.info("built %d imported modules of other packages, lake exit %d", len(external), built.returncode)
        if built.returncode:
            logger.warning("lake build of the imported modules: %s", (built.stdout + built.stderr)[-600:])
    while True:
        ready = sorted(m for m in todo if all(have(d) for d in imported[m] & set(files)))
        if not ready:
            return
        for module in ready:
            target = library / module.replace(".", "/")
            target.parent.mkdir(parents=True, exist_ok=True)
            command = [
                "lake",
                "env",
                "lean",
                f"--root={project}",
                "-o",
                f"{target}.olean",
                "-i",
                f"{target}.ilean",
                str(files[module]),
            ]
            done = subprocess.run(command, cwd=project, capture_output=True, text=True, check=False, timeout=1800)
            if done.returncode:
                output = done.stdout + done.stderr
                logger.warning("%s did not compile: %s ... %s", module, output[:600], output[-300:])
            todo.discard(module)


def export_constants(project: Path, exporters: Path, out: Path, modules: list[str]) -> None:
    binary = export.build(exporters, export.toolchain_of(project))
    export.run(binary, project, out, modules)


def copy_checkout(checkout: Path, target: Path, recorded: str) -> Path:
    shutil.copytree(checkout, target, ignore=shutil.ignore_patterns(".git", ".lake"), dirs_exist_ok=True)
    return project_directory(target, recorded)
