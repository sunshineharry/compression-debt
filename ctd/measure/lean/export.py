"""Export of every constant of a compiled Lean environment.

Paper: Methods, "Written and unfolded lengths". The exporter (ShapeExport.lean) loads the modules, then writes one JSON
line per constant: name, module, kernel kind, whether the elaborator generated it, the constants used in its type and
value, and the size of both expressions. It is compiled once per Lean toolchain into a native program (interpreting it
is far too slow for hundreds of thousands of constants) and run with the library path of the project. ``importModules``
takes a list in toolchains before 2024; ``ShapeExportList.lean`` is the variant for them.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
VARIANTS = ("ShapeExport", "ShapeExportList")
LAKEFILE = (
    "import Lake\nopen Lake DSL\npackage shapeexport\n@[default_target] lean_exe shapeexport where\n"
    "  root := `Main\n  supportInterpreter := true\n"
)


def toolchain_of(project: Path) -> str:
    """The Lean toolchain a project pins (its ``lean-toolchain`` file), else the one on the path."""
    pinned = project / "lean-toolchain"
    if pinned.exists():
        return pinned.read_text().strip()
    return subprocess.run(["lean", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]


def check_on_path(toolchain: str) -> None:
    """The exporter must be built and run with the toolchain the project pins, which is the one on the path."""
    version = subprocess.run(["lean", "--version"], capture_output=True, text=True, check=True).stdout
    want = re.sub(r"^.*[:/]v?", "", toolchain)
    if f"version {want}" not in version and f"version 4.0.0-{want}" not in version:  # a nightly reports 4.0.0-nightly-…
        raise RuntimeError(f"toolchain {toolchain} is not the Lean on the path ({version.splitlines()[0]})")


def build(cache: Path, toolchain: str) -> Path:
    """Compile the exporter for the Lean on the path; the program is cached per toolchain."""
    check_on_path(toolchain)
    target = cache / re.sub(r"[/:]", "_", toolchain)
    binary = target / "shapeexport"
    if binary.exists():
        return binary
    target.mkdir(parents=True, exist_ok=True)
    (target / "lean-toolchain").write_text(toolchain + "\n")
    for variant in VARIANTS:
        shutil.copy(HERE / f"{variant}.lean", target / "Main.lean")
        (target / "lakefile.lean").write_text(LAKEFILE)
        shutil.rmtree(target / ".lake", ignore_errors=True)
        built = subprocess.run(["lake", "build"], cwd=target, capture_output=True, text=True)
        (target / "build.log").write_text(built.stdout + built.stderr)
        candidates = [target / ".lake/build/bin/shapeexport", target / "build/bin/shapeexport"]
        found = next((c for c in candidates if c.exists()), None)
        if found:
            shutil.copy(found, binary)
            shutil.rmtree(target / ".lake", ignore_errors=True)  # keep the program only
            logger.info("exporter built with %s for %s", variant, toolchain)
            return binary
    raise RuntimeError(f"the exporter does not compile for {toolchain}: {target / 'build.log'}")


CONFLICT = re.compile(r"import (\S+) failed, environment already contains")
MODULE_NAME = re.compile(r"[^\W\d][\w]*(\.[^\W\d][\w]*)*")


def _attempt(binary: Path, project: Path, out: Path, modules: list[str], lean_path: list[Path] | None) -> tuple[bool, str]:
    """One run of the exporter on ``modules``; returns whether it succeeded and its output."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if (project / "lakefile.lean").exists() or (project / "lakefile.toml").exists():
        cmd = ["lake", "env", str(binary), str(out), *modules]
        env = os.environ.copy()
    else:
        libdir = subprocess.run(["lean", "--print-libdir"], capture_output=True, text=True, check=True).stdout.strip()
        cmd = [str(binary), str(out), *modules]
        env = {**os.environ, "LEAN_PATH": ":".join([*(str(p) for p in lean_path or []), libdir])}
    done = subprocess.run(cmd, cwd=project, env=env, capture_output=True, text=True)
    return done.returncode == 0, done.stdout + done.stderr


def run(binary: Path, project: Path, out: Path, modules: list[str], lean_path: list[Path] | None = None) -> None:
    """Export the constants of ``modules`` and everything they import.

    Inside a Lake project the library path comes from ``lake env``; otherwise from ``lean_path`` and the toolchain.
    Modules of a project can define the same name (several executables with a ``main``, an old copy kept next to the
    new one, two sub-projects with the same notation), and Lean refuses to import them together. Then:
    (1) all modules together; (2) after a name conflict, one group per top-level namespace, moving the module the
    error names out of its group and exporting it alone; (3) after any other failure (a module that did not compile,
    a broken import chain), one module at a time. A constant is written once, at its first appearance.
    """
    modules = [m for m in modules if MODULE_NAME.fullmatch(m)]
    logger.info("exporting %d modules from %s", len(modules), project)
    ok, log = _attempt(binary, project, out, modules, lean_path)
    if ok:
        return
    part = out.with_suffix(".part")
    seen: set[str] = set()
    out.write_text("")

    def keep(source: Path) -> None:
        with out.open("a") as target, source.open() as lines:
            for line in lines:
                name = line[:400].split('"n":"', 1)
                key = name[1].split('"', 1)[0] if len(name) > 1 else line
                if key not in seen:
                    seen.add(key)
                    target.write(line)

    def one(ms: list[str]) -> bool:
        success, _ = _attempt(binary, project, part, ms, lean_path)
        if success:
            keep(part)
        return success

    groups: dict[str, list[str]] = {}
    for m in modules:
        groups.setdefault(m.split(".")[0] if CONFLICT.search(log) else m, []).append(m)
    singles: list[str] = []
    for members in sorted(groups.values(), key=len, reverse=True):
        main = list(members)
        while main:
            success, group_log = _attempt(binary, project, part, main, lean_path)
            if success:
                keep(part)
                break
            named = CONFLICT.search(group_log)
            if named is None:
                singles += main
                break
            if named.group(1) not in main:  # the conflict comes from an indirect import: leave the group to the singles
                singles += main
                break
            main.remove(named.group(1))
            singles.append(named.group(1))
    exported = len(modules) - len(singles)
    broken = [m for m in singles if not one([m])]
    part.unlink(missing_ok=True)
    logger.info(
        "exported in groups: %d of %d modules, %d exported alone, %d failed", exported, len(modules), len(singles), len(broken)
    )
    if not seen:
        raise RuntimeError(f"no module of {project} could be exported:\n{log[-2000:]}")
