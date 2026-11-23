"""The Lean libraries of the paper and how each is measured.

Paper: Methods, "Samples of AI and human main theorems". Mathlib is measured whole at the commit of the paper.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from ctd import fields, tables
from ctd.measure.lean import compile as compile_
from ctd.measure.lean import export, shape
from ctd.measure.lean.ilean import module_references_in
from ctd.measure.lean.shape import Library
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

OPENAI_BATCH_MODULES = 2500  # closure size above which the main results of an area are split into further batches


def toolchain_roots() -> list[tuple[Path, Path]]:
    prefix = Path(subprocess.run(["lean", "--print-prefix"], capture_output=True, text=True, check=True).stdout.strip())
    return [(prefix / "lib" / "lean", prefix / "src" / "lean")]


def library_directory(package: Path) -> Path:
    """Where Lake puts the .olean/.ilean files of a package: ``.lake/build/lib/lean`` since Lean 4.17, ``.lake/build/lib``
    after the move of the build directory, ``build/lib`` before it."""
    for candidate in (
        package / ".lake" / "build" / "lib" / "lean",
        package / ".lake" / "build" / "lib",
        package / "build" / "lib",
    ):
        if candidate.is_dir():
            return candidate
    return package / ".lake" / "build" / "lib"


def package_roots(project: Path) -> list[tuple[Path, Path]]:
    """Compiled packages of a Lake project (``.lake/packages``, ``lake-packages`` before it), then the project itself."""
    packages = sorted([*(project / ".lake" / "packages").glob("*"), *(project / "lake-packages").glob("*")])
    return [(library_directory(d), d) for d in [*packages, project]]


def module_rows(library: str, directory: Path) -> pd.DataFrame:
    """The constants each module of a library refers to, apart from what the library defines itself: one row per module and
    name, read from every .ilean file of the build directory, as ``written_names`` rows without a caller."""
    references = module_references_in(directory)
    own = set().union(*[defined for _, defined in references.values()])
    rows = [(module, name) for module, (used, _) in sorted(references.items()) for name in sorted(used - own)]
    frame = pd.DataFrame(rows, columns=["module", "callee"])
    frame.insert(0, "library", library)
    frame["caller"], frame["part"], frame["exact"], frame["written"] = None, None, True, True
    return frame[["library", "caller", "callee", "part", "module", "exact", "written"]]


def write(work: Workdir, result: dict) -> None:
    tables.replace_library(tables.RESULTS, result["results"], work.tables)
    tables.replace_library(tables.DECLARATIONS, result["declarations"], work.tables)
    tables.replace_library(tables.WRITTEN_NAMES, result["written_names"], work.tables)
    tables.replace_library(tables.MODULE_IMPORTS, result["module_imports"], work.tables)


def mathlib(work: Workdir) -> None:
    """Mathlib at the commit named in sources.toml: export, read, measure."""
    checkout = work.downloads / "lean" / "mathlib" / "mathlib4"
    binary = export.build(work.downloads / "lean" / "exporters", export.toolchain_of(checkout))
    dump = work.tables / "export" / "mathlib.jsonl"
    export.run(binary, checkout, dump, ["Mathlib"])
    roots = toolchain_roots() + package_roots(checkout)
    # "mathlib" stands for Mathlib and the packages it is built on: declarations of all of them go to the tables
    lib = Library("mathlib", roots, ("Mathlib",), ("",), field_of=lambda m: fields.mathlib_group(m))
    constants = shape.read_export(dump)
    write(work, shape.measure(constants, *shape.read_declarations(constants, roots), lib))


def _extract_release(work: Workdir, target: Path) -> None:
    """``lean/`` of the release at its pinned commit, from the git objects of the download, into ``target``."""
    repo = work.downloads / "lean" / "openai" / "math"
    commit = work.recorded()["openai"]["commit"]
    archive = subprocess.Popen(
        ["git", "-c", "safe.directory=*", "-C", str(repo), "archive", commit, "lean"], stdout=subprocess.PIPE
    )
    subprocess.run(["tar", "-x", "-C", str(target)], stdin=archive.stdout, check=True)
    if archive.wait():
        raise RuntimeError(f"git archive of {commit} failed in {repo}")


def openai_sources(work: Workdir) -> Path:
    """The release's Lean sources, extracted into a temporary local directory.

    The release has more than 100,000 files; a work tree on a shared disk is far too slow to read file by file.
    """
    target = Path(tempfile.mkdtemp(prefix="openai-"))
    _extract_release(work, target)
    return target


def openai_mains(sources: Path) -> dict[str, tuple[str, str]]:
    """The release's main results that depend on Mathlib only: declaration -> (module, area), from formalization.yaml."""
    import yaml  # noqa: PLC0415

    core = {
        "Mathlib",
        "Init",
        "Lean",
        "Std",
        "Batteries",
        "Aesop",
        "Qq",
        "ProofWidgets",
        "Plausible",
        "LeanSearchClient",
        "ImportGraph",
        "Lake",
    }
    listing = yaml.safe_load((sources / "lean" / "formalization.yaml").read_text())["status"]["main_results"]
    graph = _import_graph(sources)
    mains = {}
    for item in listing:
        module = item["file"][: -len(".lean")].replace("/", ".")
        external = {i.split(".")[0] for m in _closure(graph, module) for i in graph.get(m, [])} - core - {"OAI"}
        if not external:
            mains[item["declaration"]] = (module, item["file"].split("/")[1])
    return mains


def _import_graph(sources: Path) -> dict[str, list[str]]:
    pattern = re.compile(r"^\s*(?:public\s+)?(?:meta\s+)?import\s+(?:all\s+)?([\w.«»'-]+)", re.M)
    graph = {}
    for f in (sources / "lean" / "OAI").rglob("*.lean"):
        module = ".".join(f.relative_to(sources / "lean").with_suffix("").parts)
        graph[module] = pattern.findall(f.read_text(errors="replace"))
    return graph


def _closure(graph: dict[str, list[str]], module: str) -> set[str]:
    seen, stack = {module}, [module]
    while stack:
        for i in graph.get(stack.pop(), []):
            if i.startswith("OAI.") and i not in seen:
                seen.add(i)
                stack.append(i)
    return seen


def openai_batches(sources: Path, modules: set[str]) -> list[list[str]]:
    """Modules of the main results grouped by area; an area is split when the closure of a batch passes the memory limit."""
    graph = _import_graph(sources)
    by_area: dict[str, list[str]] = {}
    for m in sorted(modules):
        by_area.setdefault(m.split(".")[1], []).append(m)
    batches = []
    for area in sorted(by_area):
        current, seen = [], set()
        for m in by_area[area]:
            c = _closure(graph, m)
            if current and len(seen | c) > OPENAI_BATCH_MODULES:
                batches.append(current)
                current, seen = [], set()
            current.append(m)
            seen |= c
        batches.append(current)
    return batches


def openai_project(work: Workdir) -> Path:
    """The release's Lean project (``lean/`` of the release at the pinned commit), extracted to a persistent directory."""
    root = work.downloads / "lean" / "openai" / "release"
    if not (root / "lean" / "lakefile.lean").exists():
        root.mkdir(parents=True, exist_ok=True)
        _extract_release(work, root)
    return root / "lean"


OPENAI_THREADS = (5, 2, 1, 1)  # Lean threads of each pass; a file that needs much memory is stopped, later passes redo only those


def build_openai(work: Workdir, batches: list[int] | None = None) -> Path:
    """Compile the import closures of the main results that depend on Mathlib only (with ``batches``, only those of these
    batches), against the Mathlib of the release's own manifest (the pinned commit); returns the build directory (the folder
    that holds ``lib/lean``)."""
    project = openai_project(work)
    mains = openai_mains(project.parent)
    modules = {m for m, _ in mains.values()}
    if batches is not None:
        modules = {m for i, group in enumerate(openai_batches(project.parent, modules)) if i in batches for m in group}
    targets = [f"{m}:olean" for m in sorted(modules)]
    with compile_.toolchain(work.downloads / "lean" / "toolchains", export.toolchain_of(project)):
        env = compile_.prepare(project, work.downloads / "lean" / "mathlib" / "cache", compile_.manifest_dependencies(project))
        tail = ""
        for threads in OPENAI_THREADS:
            done = compile_.lake(["lake", "build", *targets], project, {**env, "LEAN_NUM_THREADS": str(threads)})
            logger.info("release build with %d threads: lake exit %d", threads, done.returncode)
            if done.returncode == 0:
                return project / ".lake" / "build"
            tail = (done.stdout + done.stderr)[-800:]
    raise RuntimeError("the release did not build: " + tail)


def openai(work: Workdir, build: Path) -> None:
    """The OpenAI release: export and measure each batch against Mathlib and the compiled release in ``build``."""
    sources = openai_sources(work)
    try:
        _openai(work, build, sources)
    finally:
        shutil.rmtree(sources, ignore_errors=True)


def _openai(work: Workdir, build: Path, sources: Path) -> None:
    mathlib_dir = work.downloads / "lean" / "mathlib" / "mathlib4"
    mains = openai_mains(sources)
    roots = toolchain_roots() + package_roots(mathlib_dir) + [(build / "lib" / "lean", sources / "lean")]
    lean_path = [r[0] for r in roots[1:]]
    binary = export.build(work.downloads / "lean" / "exporters", export.toolchain_of(mathlib_dir))
    parts: dict[str, list[pd.DataFrame]] = {
        "results": [],
        "declarations": [],
        "written_names": [],
        "module_imports": [],
    }
    for i, batch in enumerate(openai_batches(sources, {m for m, _ in mains.values()})):
        dump = work.tables / "export" / f"openai_{i:02d}.jsonl"
        export.run(binary, build, dump, batch, lean_path=lean_path)
        constants = shape.read_export(dump)
        lib = Library("openai", roots, ("OAI",), ("OAI",), keep=frozenset(mains), main=frozenset(mains), field_of=lambda m: None)
        result = shape.measure(constants, *shape.read_declarations(constants, roots), lib)
        areas = {name: a for name, (_, a) in mains.items()}
        result["results"]["field"] = [fields.openai_group(areas[n]) if n in areas else None for n in result["results"].name]
        for key in parts:
            parts[key].append(result[key])
    keys = {
        "results": ["name"],
        "declarations": ["name"],
        "written_names": ["caller", "callee", "part"],
        "module_imports": ["module", "imported"],
    }
    merged = {k: pd.concat(v, ignore_index=True).drop_duplicates(keys[k]) for k, v in parts.items()}
    merged["written_names"] = pd.concat(
        [merged["written_names"], module_rows("openai", build / "lib" / "lean")], ignore_index=True
    )
    merged["module_imports"] = openai_imports(sources)
    write(work, merged)


def openai_imports(sources: Path) -> pd.DataFrame:
    """Every import line of the release's modules, read from the source (the import closure of a main theorem is the one
    that decides what is measured, so it is read from the same graph and not only from the modules that were compiled)."""
    rows = [("openai", m, i) for m, imported in sorted(_import_graph(sources).items()) for i in dict.fromkeys(imported)]
    return pd.DataFrame(rows, columns=["library", "module", "imported"])


def projects(work: Workdir, only: list[str] | None = None) -> None:
    """The census projects with a proved main result (the full sample), each built with the toolchain and the Mathlib cache
    it pins, in a temporary directory, and measured."""
    goals = pd.read_csv(work.records / "annotations" / "main_results" / "result.tsv", sep="\t", dtype=str, keep_default_na=False)
    census = work.measured_projects()
    if only:
        census = census[census.repo.isin(only)]
    msc = pd.read_csv(work.records / "annotations" / "field" / "result.tsv", sep="\t", dtype=str).set_index("repo").msc
    field = msc.map(lambda x: fields.msc_group(int(x)))  # the field group follows from the MSC class (fields.py)
    for repo, directory in zip(census.repo, census["project_directory"], strict=True):
        library = _library_factory(repo, goals, field)
        result = _compiled(work, repo, directory, library)
        if result is None:
            continue
        write(work, result)  # one project at a time: a long run keeps what it has measured
        logger.info("%s: %d results", repo, len(result["results"]))


def _library_factory(repo: str, goals: pd.DataFrame, field: pd.Series):
    main = frozenset(goals.declaration[goals.repo == repo])

    def library(roots, own) -> Library:
        names = tuple(m + "$" for m in own)
        return Library(repo, roots, names, names, main=main, field_of=lambda _m: field.get(repo))

    return library


def _with_module_rows(result: dict, repo: str, directory: Path) -> dict:
    result["written_names"] = pd.concat([result["written_names"], module_rows(repo, directory)], ignore_index=True)
    return result


def _compiled(work: Workdir, repo: str, directory: str, library) -> dict | None:
    """Build the project at its census commit with its pinned toolchain and Mathlib cache, then measure it."""
    checkout = work.downloads / "lean" / "projects" / repo.replace("/", "__")
    if not checkout.exists():
        logger.error("project %s is not downloaded", repo)
        return None
    with tempfile.TemporaryDirectory(prefix="project-") as temp:
        project = compile_.copy_checkout(checkout, Path(temp) / "src", directory)
        try:
            with compile_.toolchain(work.downloads / "lean" / "toolchains", export.toolchain_of(project)):
                dependencies = compile_.manifest_dependencies(project)
                status = compile_.build(project, work.downloads / "lean" / "mathlib" / "cache", dependencies)
                for problem in compile_.check_dependencies(project, {d["package"]: d["rev"] for d in dependencies}):
                    logger.error("%s: dependency %s", repo, problem)
                lib_dir = compile_.build_directory(project)
                lib_dir.mkdir(parents=True, exist_ok=True)
                compile_.build_rest(project, lib_dir)
                own = compile_.compiled_modules(lib_dir)
                if status != 0:
                    logger.warning("%s: lake build exited with %d; %d modules compiled", repo, status, len(own))
                dump = work.tables / "export" / f"{repo.replace('/', '__')}.jsonl"
                compile_.export_constants(project, work.downloads / "lean" / "exporters", dump, own)
                roots = toolchain_roots() + package_roots(project)
                constants = shape.read_export(dump)
                result = shape.measure(constants, *shape.read_declarations(constants, roots), library(roots, own))
                return _with_module_rows(result, repo, lib_dir)
        except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
            logger.error("cannot measure %s: %s", repo, error)
            return None


def project_versions(work: Workdir) -> None:
    """The ``projects`` table: the toolchain a project pins at its measured commit and that commit's date, read from the
    downloaded checkout without compiling. The projects are those with a main theorem (the ones that are measured)."""
    census = work.measured_projects()
    rows = [
        {
            "library": repo,
            **compile_.pinned_version(work.downloads / "lean" / "projects" / repo.replace("/", "__"), commit, directory),
        }
        for repo, commit, directory in zip(census.repo, census["commit"], census.project_directory, strict=True)
    ]
    tables.write(tables.PROJECTS, pd.DataFrame(rows), work.tables)
    logger.info("%d project versions", len(rows))
