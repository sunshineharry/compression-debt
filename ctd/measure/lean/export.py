"""Export of every constant of a compiled Lean environment (ShapeExport.lean), as a native program built per toolchain.

Paper: Methods, "Written and unfolded lengths" (interpreting the exporter is far too slow for 10^5 constants)."""

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

SOURCE = Path(__file__).resolve().parent / "ShapeExport.lean"
LIST_IMPORTS = (".toArray {}", " {}")  # importModules takes a List in toolchains before 2024
LAKEFILE = (
    "import Lake\nopen Lake DSL\npackage shapeexport\n@[default_target] lean_exe shapeexport where\n"
    "  root := `Main\n  supportInterpreter := true\n"
)
CONFLICT = re.compile(r"import (\S+) failed, environment already contains")
MODULE_NAME = re.compile(r"[^\W\d]\w*(\.[^\W\d]\w*)*")


def lean_info(*arguments: str) -> str:
    return subprocess.run(["lean", *arguments], capture_output=True, text=True, check=True).stdout


def toolchain_of(project: Path) -> str:
    """The Lean toolchain a project pins (its ``lean-toolchain`` file), else the one on the path."""
    pinned = project / "lean-toolchain"
    return pinned.read_text().strip() if pinned.exists() else lean_info("--version").splitlines()[0]


def check_on_path(toolchain: str) -> None:
    """The exporter is built and run with the toolchain the project pins, which must be the Lean on the path."""
    version, want = lean_info("--version"), re.sub(r"^.*[:/]v?", "", toolchain)
    if f"version {want}" not in version and f"version 4.0.0-{want}" not in version:  # a nightly reports 4.0.0-nightly-…
        raise RuntimeError(f"the Lean on the path is not {toolchain} but {version.strip()}: run `python -m ctd.fetch toolchains`")


def build(cache: Path, toolchain: str) -> Path:
    """The exporter compiled with the Lean on the path, cached per toolchain; the ``List`` variant if the other fails."""
    check_on_path(toolchain)
    target = cache / re.sub(r"[/:]", "_", toolchain)
    if (binary := target / "shapeexport").exists():
        return binary
    target.mkdir(parents=True, exist_ok=True)
    (target / "lean-toolchain").write_text(toolchain + "\n")
    (target / "lakefile.lean").write_text(LAKEFILE)
    for main in (SOURCE.read_text(), SOURCE.read_text().replace(*LIST_IMPORTS)):
        (target / "Main.lean").write_text(main)
        shutil.rmtree(target / ".lake", ignore_errors=True)
        built = subprocess.run(["lake", "build"], cwd=target, capture_output=True, text=True, check=False)
        (target / "build.log").write_text(built.stdout + built.stderr)
        if found := [c for c in (target / ".lake/build/bin/shapeexport", target / "build/bin/shapeexport") if c.exists()]:
            shutil.copy(found[0], binary)
            shutil.rmtree(target / ".lake", ignore_errors=True)  # keep the program only
            return binary
    raise RuntimeError(f"the exporter does not compile for {toolchain}: {target / 'build.log'}")


def _attempt(binary: Path, project: Path, out: Path, modules: list[str], lean_path: list[Path]) -> str | None:
    """One run of the exporter on ``modules``; its output if it failed."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if any(project.glob("lakefile.*")):
        command, env = ["lake", "env", str(binary), str(out), *modules], None
    else:
        path = ":".join([*map(str, lean_path), lean_info("--print-libdir").strip()])
        command, env = [str(binary), str(out), *modules], {**os.environ, "LEAN_PATH": path}
    done = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True, check=False)
    return None if done.returncode == 0 else done.stdout + done.stderr


def run(binary: Path, project: Path, out: Path, modules: list[str], lean_path: list[Path] | None = None) -> None:
    """Export the constants of ``modules`` and of all they import, with the library path of ``lake env`` (or ``lean_path``).
    Lean refuses modules that define the same name (two ``main``, an old copy): after such a conflict, one group per top-level
    namespace, the named module taken out; after another failure, one module at a time. A constant is written once."""
    lean_path = lean_path or []
    if dropped := [m for m in modules if not MODULE_NAME.fullmatch(m)]:
        logger.warning("%d modules Lean cannot import by name are left out: %s", len(dropped), dropped)
    modules = [m for m in modules if m not in dropped]
    logger.info("exporting %d modules from %s", len(modules), project)
    if (log := _attempt(binary, project, out, modules, lean_path)) is None:
        return
    part, seen = out.with_suffix(".part"), set()
    out.write_text("")

    def export(group: list[str]) -> str | None:
        """Export ``group`` and add its constants not seen yet to ``out``; the output if it failed."""
        if (error := _attempt(binary, project, part, group, lean_path)) is None:
            with out.open("a") as target, part.open() as lines:
                for line in lines:
                    if (key := line[:400].partition('"n":"')[2].partition('"')[0] or line) not in seen:
                        seen.add(key)
                        target.write(line)
        return error

    groups: dict[str, list[str]] = {}
    for m in modules:
        groups.setdefault(m.split(".")[0] if CONFLICT.search(log) else m, []).append(m)
    alone: list[str] = []
    for members in sorted(groups.values(), key=len, reverse=True):
        while members and (error := export(members)) is not None:
            named = CONFLICT.search(error)
            if named is None or named.group(1) not in members:  # no conflict, or one from an indirect import
                alone += members
                break
            members = [m for m in members if m != named.group(1)]
            alone.append(named.group(1))
    broken = [m for m in alone if export([m]) is not None]
    part.unlink(missing_ok=True)
    logger.info("exported in groups: %d of %d modules, %d alone", len(modules) - len(alone), len(modules), len(alone))
    if broken:
        logger.warning("%d modules could not be exported: %s", len(broken), broken)
    if not seen:
        raise RuntimeError(f"no module of {project} could be exported:\n{log[-2000:]}")
