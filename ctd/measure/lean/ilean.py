"""Declarations of a compiled module, read from its reference table (.ilean) together with its source.

Paper: Methods, "Written and unfolded lengths": only names written in the source count."""

import bisect
import json
import os
from dataclasses import dataclass, field
from itertools import accumulate
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from ctd.measure.lean.syntax import block_end, command_indents, ntok, split_point, strip_comments

WORKERS = min(os.cpu_count() or 1, 8)


@dataclass(slots=True)
class Declaration:
    s_tok: int
    p_tok: int
    span: tuple[int, int, int, int]  # offsets in the source: head, end of the name, statement/proof split, end
    line: int | None  # 0-based first line, where the .ilean gives declaration ranges
    sref: list[str] = field(default_factory=list)  # constants written in the statement
    pref: list[str] = field(default_factory=list)  # constants written in the proof
    module: str = ""
    copies: list[tuple[str, list[str], list[str]]] = field(default_factory=list)  # (module, sref, pref) declared before


def module_name(file: Path, root: Path) -> str:
    """The module of a .lean, .olean or .ilean file below ``root``."""
    return ".".join(file.relative_to(root).with_suffix("").parts)


def locate(roots: list[tuple[Path, Path]], module: str) -> tuple[Path | None, Path | None]:
    """The .ilean and the source of ``module`` under the first (build directory, source directory) root that has it."""
    relative = module.replace(".", "/")
    for build, sources in roots:
        if (ilean := build / f"{relative}.ilean").exists():
            return ilean, source if (source := sources / f"{relative}.lean").exists() else None
    return None, None


def _index(line: str, col: int) -> int:
    """Character index of the UTF-16 column ``col`` (.ilean positions count UTF-16 code units)."""
    if not line or max(line) < "\U00010000":
        return col
    units = 0
    for k, ch in enumerate(line):
        if units >= col:
            return k
        units += 2 if ch >= "\U00010000" else 1
    return len(line)


def _constant(key: str) -> str | None:
    """The constant a key of the reference table names (JSON since 2024, ``c:<name>`` before)."""
    if key.startswith("{"):
        return json.loads(key).get("c", {}).get("n")
    return key[2:] if key.startswith("c:") else None


def parse_module(ilean: Path, source: Path | None) -> tuple[dict[str, Declaration], list[str], Any]:
    """Declarations of one module, its direct imports and the .ilean format version. Since 2024 (``decls``) the file gives
    declaration ranges and the declaration holding each reference; before, a declaration is a constant defined outside the
    previous one, spans from the command above its name to the next command indented no deeper, and holds what lies in it."""
    d = json.loads(ilean.read_text())
    imports = [x[0] if isinstance(x, list) else x for x in d.get("directImports", [])]
    if source is None:
        return {}, imports, d.get("version")
    lines = source.read_text(encoding="utf-8", errors="replace").split("\n")
    offsets = list(accumulate((len(t) + 1 for t in lines), initial=0))
    code = strip_comments("\n".join(lines))

    def pos(line: int, col: int) -> int:
        k = min(line, len(lines) - 1)
        return offsets[k] + _index(lines[k], col)

    refs: list[tuple[str, int, str | None]] = []  # (constant, position, holding declaration if given)
    defs: dict[str, list[int]] = {}
    for key, v in d["references"].items():
        if (name := _constant(key)) is not None:
            refs += [(name, pos(u[0], u[1]), u[4] if len(u) > 4 and isinstance(u[4], str) else None) for u in v.get("usages", [])]
            if v.get("definition"):
                defs[name] = v["definition"]
    spans: dict[str, tuple[int, int, int]] = {}  # head, end of the name, end
    if "decls" in d:
        for n, r in d["decls"].items():
            spans[n] = (pos(r[0], r[1]), pos(r[6], r[7]) if len(r) >= 8 else pos(r[0], r[1]), pos(r[2], r[3]))
    else:
        code_lines = code.split("\n")
        commands, last = command_indents(code_lines), -1
        for l0, _, l1, c1, n in sorted((r[0], r[1], r[2], r[3], n) for n, r in defs.items()):
            if l0 >= last:
                head = next((k for k in range(l0, max(l0 - 4, -1), -1) if commands[k] is not None), l0)
                last = block_end(commands, l1 + 1, len(code_lines[head]) - len(code_lines[head].lstrip(" \t")))
                spans[n] = (offsets[head], pos(l1, c1), offsets[last] if last < len(lines) else len(code))
    out: dict[str, Declaration] = {}
    for n, (head, s0, b) in spans.items():
        cut = split_point(code, s0, b)
        line = d["decls"][n][0] if "decls" in d else None
        out[n] = Declaration(ntok(code[s0:cut]), ntok(code[cut:b]), (head, s0, cut, b), line)
    order = sorted((x.span[1], n) for n, x in out.items())
    starts = [s for s, _ in order]
    for name, p, owner in refs:
        if owner is None:
            k = bisect.bisect_right(starts, p) - 1
            owner = order[k][1] if k >= 0 and p < out[order[k][1]].span[3] else None
        if owner in out:
            x = out[owner]
            if p < x.span[2]:
                x.sref.append(name)
            elif p < x.span[3]:
                x.pref.append(name)
    return out, imports, d.get("version")


def module_references(ilean: Path) -> tuple[set[str], set[str]]:
    """Constants a module uses inside its declarations (anywhere, in formats without ``decls``) and constants it defines."""
    d = json.loads(ilean.read_text())
    decls = d.get("decls")
    used: set[str] = set()
    defined: set[str] = set(decls or ())
    for key, v in d.get("references", {}).items():
        if (name := _constant(key)) is not None:
            if any(decls is None or (len(u) > 4 and u[4] in decls) for u in v.get("usages", [])):
                used.add(name)
            if v.get("definition"):
                defined.add(name)
    return used, defined


def module_references_in(directory: Path) -> dict[str, tuple[set[str], set[str]]]:
    """``module_references`` of every .ilean file below a build directory (also of modules left without an .olean)."""
    files = sorted(directory.rglob("*.ilean"))
    with Pool(WORKERS) as pool:
        found = pool.map(module_references, files, chunksize=50)
    return {module_name(f, directory): r for f, r in zip(files, found, strict=True)}
