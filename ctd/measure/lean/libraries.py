"""The Lean libraries of the paper and how each is measured.

Paper: Methods, "Samples of AI and human main theorems". Mathlib is measured whole; the OpenAI release through its main results
that depend on Mathlib only; each human project at its census commit. A step puts the toolchain it needs first on the path; a
project or main result that is not measured is logged, the others go on, and the step raises at the end.
"""

import logging
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import pandas as pd
import yaml

from ctd import fields, records, tables
from ctd.measure.lean import compile as compile_
from ctd.measure.lean import export, shape
from ctd.measure.lean.ilean import module_name, module_references_in
from ctd.measure.lean.shape import Library
from ctd.measure.lean.syntax import parse_imports
from ctd.workdir import Workdir

logger = logging.getLogger(__name__)

OPENAI_BATCH_MODULES = 2500  # closure size above which the main results of an area are split into further batches
OPENAI_THREADS = (5, 2, 1, 1)  # Lean threads per build pass; a file that needs much memory is stopped, later passes redo it
# a main result of the release is measured when its imports reach no package but Mathlib, the packages it uses, and Lean
CORE = {"Mathlib", "Batteries", "Aesop", "Qq", "ProofWidgets", "Plausible", "LeanSearchClient", "ImportGraph"}
CORE |= {"Init", "Lean", "Std", "Lake"}


def _add_module_rows(result: shape.Tables, library: str, directory: Path) -> None:
    """Add ``written_names`` rows without a caller: constants each built module uses in its declarations, from outside it."""
    references = module_references_in(directory)
    own = set().union(*(defined for _, defined in references.values()))
    rows = [(library, None, n, None, m, True, True) for m, (used, _) in sorted(references.items()) for n in sorted(used - own)]
    result["written_names"] = pd.concat([result["written_names"], pd.DataFrame(rows, columns=tables.WRITTEN_NAMES.column_names)])


def write(work: Workdir, result: shape.Tables, library: str) -> None:
    for table in (tables.RESULTS, tables.DECLARATIONS, tables.WRITTEN_NAMES, tables.MODULE_IMPORTS):
        tables.replace_library(table, result[table.name], work.tables, drop=(library,))


def _exporter(work: Workdir, project: Path) -> Path:
    return export.build(work.lean / "exporters", export.toolchain_of(project))


def mathlib(work: Workdir) -> None:
    """Mathlib at the commit named in sources.toml: export, read, measure. "mathlib" stands for Mathlib and the packages it is
    built on: the declarations of all of them go to the tables."""
    checkout, dump = work.lean / compile_.MATHLIB, work.tables / "export" / "mathlib.jsonl"
    with compile_.toolchain(work, export.toolchain_of(checkout)):
        export.run(_exporter(work, checkout), checkout, dump, ["Mathlib"])
        result = shape.measure_export(dump, Library("mathlib", compile_.library_roots(checkout), ("Mathlib",), ("",)))
    result["results"]["field"] = result["results"]["module"].map(fields.mathlib_group)
    write(work, result, "mathlib")


def _extract_release(work: Workdir, target: Path) -> None:
    """``lean/`` of the release at its pinned commit, from the git objects of the download, into ``target``."""
    repository, commit = work.lean / compile_.RELEASE, records.sources(work)["openai"]["commit"]
    with subprocess.Popen([*compile_.GIT, "-C", str(repository), "archive", commit, "lean"], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-x", "-C", str(target)], stdin=archive.stdout, check=True)
    if archive.returncode:
        raise RuntimeError(f"git archive of {commit} failed in {repository}")


def openai_sources(work: Workdir) -> Path:
    """The release's Lean sources in a temporary local directory (100,000 files on a shared disk read far too slowly)."""
    target = Path(tempfile.mkdtemp(prefix="openai-"))
    _extract_release(work, target)
    return target


@cache
def _import_graph(sources: Path) -> dict[str, list[str]]:
    lean = sources / "lean"
    return {module_name(f, lean): parse_imports(f.read_text(errors="replace")) for f in (lean / "OAI").rglob("*.lean")}


def _closure(graph: dict[str, list[str]], module: str) -> set[str]:
    seen, stack = {module}, [module]
    while stack:
        for i in graph.get(stack.pop(), []):
            if i.startswith("OAI.") and i not in seen:
                seen.add(i)
                stack.append(i)
    return seen


def openai_mains(sources: Path) -> dict[str, tuple[str, str]]:
    """The release's main results that depend on Mathlib only: declaration -> (module, area), from formalization.yaml."""
    listing = yaml.safe_load((sources / "lean" / "formalization.yaml").read_text())["status"]["main_results"]
    graph, mains = _import_graph(sources), {}
    for item in listing:
        module = item["file"].removesuffix(".lean").replace("/", ".")
        if not {i.split(".")[0] for m in _closure(graph, module) for i in graph.get(m, [])} - CORE - {"OAI"}:
            mains[item["declaration"]] = (module, item["file"].split("/")[1])
    return mains


def openai_batches(sources: Path, modules: set[str]) -> list[list[str]]:
    """Modules of the main results grouped by area; an area is split when the closure of a batch passes the memory limit."""
    graph, batches = _import_graph(sources), []
    for area in sorted({m.split(".")[1] for m in modules}):
        current: list[str] = []
        seen: set[str] = set()
        for m in sorted(m for m in modules if m.split(".")[1] == area):
            closure = _closure(graph, m)
            if current and len(seen | closure) > OPENAI_BATCH_MODULES:
                batches.append(current)
                current, seen = [], set()
            current.append(m)
            seen |= closure
        batches.append(current)
    return batches


def openai_project(work: Workdir) -> Path:
    """The release's Lean project (``lean/`` of the release at the pinned commit), extracted to a persistent directory."""
    root = work.lean / "openai" / "release"
    if not (root / "lean" / "lakefile.lean").exists():
        root.mkdir(parents=True, exist_ok=True)
        _extract_release(work, root)
    return root / "lean"


def build_openai(work: Workdir, batches: list[int] | None = None) -> Path:
    """Compile the import closures of the measured main results (of ``batches`` only); returns the folder of ``lib/lean``."""
    project = openai_project(work)
    modules = {m for m, _ in openai_mains(project.parent).values()}
    if batches is not None:
        modules = {m for i, group in enumerate(openai_batches(project.parent, modules)) if i in batches for m in group}
    targets = [f"{m}:olean" for m in sorted(modules)]
    with compile_.toolchain(work, export.toolchain_of(project)):
        env, tail = compile_.prepare(project, work), ""
        for threads in OPENAI_THREADS:
            done = compile_.lake(["lake", "build", *targets], project, env={**env, "LEAN_NUM_THREADS": str(threads)})
            logger.info("release build with %d threads: lake exit %d", threads, done.returncode)
            if done.returncode == 0:
                return project / ".lake" / "build"
            tail = (done.stdout + done.stderr)[-800:]
    raise RuntimeError("the release did not build: " + tail)


def openai(work: Workdir, build: Path) -> None:
    """The OpenAI release, batch by batch against Mathlib and ``build``; module imports: the import lines of its source."""
    sources = openai_sources(work)
    try:
        mains, checkout, parts = openai_mains(sources), work.lean / compile_.MATHLIB, []
        with compile_.toolchain(work, export.toolchain_of(checkout)):
            roots = [*compile_.library_roots(checkout), (build / "lib" / "lean", sources / "lean")]
            binary = _exporter(work, checkout)
            lib = Library("openai", roots, ("OAI",), ("OAI",), keep=frozenset(mains), main=frozenset(mains))
            for i, batch in enumerate(openai_batches(sources, {m for m, _ in mains.values()})):
                dump = work.tables / "export" / f"openai_{i:02d}.jsonl"
                export.run(binary, build, dump, batch, lean_path=[directory for directory, _ in roots[1:]])
                parts.append(shape.measure_export(dump, lib))
        keys = {"results": ["name"], "declarations": ["name"], "written_names": ["caller", "callee", "part"]}  # kept once
        merged = {k: pd.concat([p[k] for p in parts]).drop_duplicates(columns) for k, columns in keys.items()}
        merged["results"]["field"] = [fields.openai_group(mains[n][1]) if n in mains else None for n in merged["results"]["name"]]
        _add_module_rows(merged, "openai", build / "lib" / "lean")
        imports = [("openai", m, i) for m, imported in sorted(_import_graph(sources).items()) for i in dict.fromkeys(imported)]
        write(work, {**merged, "module_imports": pd.DataFrame(imports, columns=tables.MODULE_IMPORTS.column_names)}, "openai")
        if missing := sorted(set(mains) - set(merged["results"]["name"])):
            raise RuntimeError(f"{len(missing)} targets failed: {missing}")
    finally:
        shutil.rmtree(sources, ignore_errors=True)


def projects(work: Workdir, only: list[str] | None = None) -> None:
    """The census projects with a proved main result, each built in a temporary copy with the toolchain and the Mathlib cache
    it pins, measured, and written at once (a long run keeps what it has); their main theorems stay results of their own."""
    census, mains = records.measured_projects(work), records.main_results(work)
    failed = sorted(set(only or ()) - set(census["repo"]))  # names that are not measured projects
    for repo, directory, field in zip(census["repo"], census["project_directory"], census["field"], strict=True):
        if only and repo not in only:
            continue
        main = frozenset(mains["declaration"][mains["repo"] == repo])
        if (result := _compiled(work, repo, directory, main)) is None:
            failed.append(repo)
            continue
        result["results"]["field"] = field
        write(work, result, repo)
        logger.info("%s: %d results", repo, len(result["results"]))
        if missing := sorted(main - set(result["results"]["name"])):
            logger.error("%s: main theorems not measured: %s", repo, missing)
            failed.append(repo)
    if failed:
        raise RuntimeError(f"{len(failed)} targets failed: {failed}")


def _compiled(work: Workdir, repo: str, directory: str, main: frozenset[str]) -> shape.Tables | None:
    """The tables of a project, built at its census commit with its pinned toolchain and Mathlib cache; None if it fails."""
    if not (checkout := work.project_checkout(repo)).exists():
        logger.error("project %s is not downloaded", repo)
        return None
    with tempfile.TemporaryDirectory(prefix="project-") as temp:
        try:
            project = compile_.copy_checkout(checkout, Path(temp) / "src", directory)
            with compile_.toolchain(work, export.toolchain_of(project)):
                library, own, status = compile_.build(project, work)
                if status:
                    logger.warning("%s: lake build exited with %d; %d modules compiled", repo, status, len(own))
                dump = work.tables / "export" / f"{checkout.name}.jsonl"
                export.run(_exporter(work, project), project, dump, own)
                names = tuple(m + "$" for m in own)
                lib = Library(repo, compile_.library_roots(project), names, names, keep=main, main=main)
                result = shape.measure_export(dump, lib)
                _add_module_rows(result, repo, library)
                return result
        except (subprocess.SubprocessError, OSError, RuntimeError, ValueError, KeyError) as error:
            logger.error("cannot measure %s: %s", repo, error)
            return None


def project_versions(work: Workdir) -> None:
    """The ``projects`` table: each project's pinned toolchain and the UTC date of its measured commit, without compiling."""
    census = records.measured_projects(work)
    columns = zip(census["repo"], census["commit"], census["project_directory"], strict=True)
    rows = [{"library": r, **compile_.pinned_version(work.project_checkout(r), c, d)} for r, c, d in columns]
    tables.write(tables.PROJECTS, pd.DataFrame(rows), work.tables)
    logger.info("%d project versions", len(rows))
