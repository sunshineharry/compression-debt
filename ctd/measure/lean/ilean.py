"""Names written in source, read from the compiled reference tables (.ilean) together with the source.

Paper: Methods, "Written and unfolded lengths": names are read from the .ilean files and the source, and only names
written in the source are counted. Declarations carry the token counts of their statement and proof and the constants
written in each.
"""

import bisect
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ctd.measure.lean.tokens import TOK, ntok, split_point, strip_comments


def mod_path(mod, ext):
    return mod.replace(".", "/") + ext


class Locator:
    def __init__(self, roots):
        self.roots = [r.split(":") for r in roots]

    def find(self, mod):
        for lib, src in self.roots:
            il = os.path.join(lib, mod_path(mod, ".ilean"))
            if os.path.exists(il):
                sp = os.path.join(src, mod_path(mod, ".lean"))
                return il, (sp if os.path.exists(sp) else None)
        return None, None


def utf16_to_idx(line, col):
    if line.isascii() or all(ord(ch) < 0x10000 for ch in line):
        return col
    u = 0
    for k, ch in enumerate(line):
        if u >= col:
            return k
        u += 2 if ord(ch) >= 0x10000 else 1
    return len(line)


TOPCMD = re.compile(
    r"^(?:@\[|/--|/-!|theorem|lemma|def|abbrev|instance|structure|class|inductive|opaque|axiom|irreducible_def|example|"
    r"private|protected|noncomputable|nonrec|partial|unsafe|scoped|public|end\b|namespace|section|open|variable|universe|"
    r"attribute|set_option|#|local|macro|syntax|notation|infix|prefix|postfix|elab|deriving|mutual|export|alias|initialize|builtin_initialize|"
    r"add_decl_doc|compile_inductive|run_cmd|run_meta|register_|declare_|library_note|assert_not_exists|proof_wanted|"
    r"simproc|dsimproc|builtin_simproc|grind_pattern|unif_hint|omit|include|seal|unseal|suppress_compilation|meta\b|lemma)"
)


def parse_module(il, sp, *, include_tokens=False):
    """Declarations of one module: ``{name: dict(s_tok, p_tok, sref, pref)}``.

    ``sref`` and ``pref`` are the constants written in the statement and in the proof. New .ilean format (with ``decls``):
    the span of a declaration and the declaration that holds each reference are given by the file. Old format
    (before 2024, references only): a declaration is a constant with a definition position in this module; it ends at
    the next command indented no deeper than its first line, and references are assigned to declarations by position.
    """
    with open(il) as f:
        d = json.load(f)
    lines = None
    if sp:
        with open(sp, encoding="utf-8", errors="replace") as f:
            lines = f.read().split("\n")
    out = {}
    if lines is None:
        return out, d.get("version")
    offs = np.cumsum([0] + [len(text) + 1 for text in lines])
    text = "\n".join(lines)
    code = strip_comments(text)
    nl = len(lines)

    def pos(line, col):
        k = min(line, nl - 1)
        return int(offs[k]) + utf16_to_idx(lines[k], col)

    refs = []  # (target constant, position, holding declaration or None)
    for key, v in d["references"].items():
        if key.startswith("{"):
            k = json.loads(key)
            if "c" not in k:
                continue
            tgt = k["c"]["n"]
        elif key.startswith("c:"):
            tgt = key[2:]
        else:
            continue
        for u in v.get("usages", []):
            refs.append((tgt, pos(u[0], u[1]), u[4] if len(u) > 4 and isinstance(u[4], str) else None))
        if "decls" not in d and v.get("definition"):
            r = v["definition"]
            d.setdefault("_defs", {})[tgt] = r
    spans = {}
    if "decls" in d:
        for name, r in d["decls"].items():
            b = pos(r[2], r[3])
            sel_end = pos(r[6], r[7]) if len(r) >= 8 else pos(r[0], r[1])
            spans[name] = (sel_end, split_point(code[:b], sel_end), b)
    else:
        defs = sorted(((r[0], r[1], r[2], r[3], n) for n, r in d.get("_defs", {}).items()))
        code_lines = code.split("\n")
        # Definition positions inside a declaration (structure fields and constructors, constructors of an inductive
        # type, generated declarations of the same name) are not declarations of their own, as in the new format:
        # their names resolve to the nearest prefix with a position (``Prod.fst`` counts as ``Prod``).

        def ind(L):
            return len(code_lines[L]) - len(code_lines[L].lstrip(" \t"))

        cmd = [bool(code_lines[L].strip()) and bool(TOPCMD.match(code_lines[L].lstrip(" \t"))) for L in range(nl)]
        cur_end = -1
        for l0, _c0, l1, c1, n in defs:
            if l0 < cur_end:
                continue
            h = l0
            for L in range(l0, max(l0 - 4, -1), -1):
                if cmd[L]:
                    h = L
                    break
            hi = ind(h)
            end_line = nl
            for L in range(l1 + 1, nl):
                if cmd[L] and ind(L) <= hi:
                    end_line = L
                    break
            cur_end = end_line
            sel_end = pos(l1, c1)
            b = int(offs[end_line]) if end_line < nl else len(code)
            spans[n] = (sel_end, split_point(code[:b], sel_end), b)
    for n, (s0, cut, b) in spans.items():
        out[n] = dict(s_tok=ntok(code[s0:cut]), p_tok=ntok(code[cut:b]), sref=[], pref=[])
        if "decls" in d:
            out[n]["line"] = d["decls"][n][0]
        if include_tokens:
            out[n].update(s_tokens=TOK.findall(code[s0:cut]), p_tokens=TOK.findall(code[cut:b]), source_span=(s0, cut, b))
    order = sorted((s0, n) for n, (s0, cut, b) in spans.items())
    starts = [x[0] for x in order]
    for tgt, p, owner in refs:
        if owner is None:
            k = bisect.bisect_right(starts, p) - 1
            if k < 0:
                continue
            owner = order[k][1]
            if p >= spans[owner][2]:
                continue
        if owner not in spans:
            continue
        s0, cut, b = spans[owner]
        if p < cut:
            out[owner]["sref"].append(tgt)
        elif p < b:
            out[owner]["pref"].append(tgt)
    return out, d.get("version")


def module_references(il: str) -> tuple[set[str], set[str]]:
    """Constants with a usage in a module, and the constants it defines (every constant, with or without a declaration)."""
    with open(il) as f:
        d = json.load(f)
    used, defined = set(), set()
    for key, v in d.get("references", {}).items():
        if key.startswith("{"):
            j = json.loads(key)
            if "c" not in j:
                continue
            name = j["c"]["n"]
        elif key.startswith("c:"):
            name = key[2:]
        else:
            continue
        if v.get("usages"):
            used.add(name)
        if v.get("definition"):
            defined.add(name)
    return used, defined | set(d.get("decls", {}))


def direct_imports(il: str) -> list[str]:
    """Modules that the module of an .ilean file imports directly."""
    return [x[0] if isinstance(x, list) else x for x in json.load(open(il)).get("directImports", [])]


def module_references_in(directory: Path) -> dict[str, tuple[set[str], set[str]]]:
    """``module_references`` of every .ilean file below a build directory, by module name (also modules that did not compile
    to an .olean but left an .ilean)."""
    files = sorted(directory.rglob("*.ilean"))
    with Pool(6) as pool:
        found = pool.map(module_references, [str(f) for f in files], chunksize=50)
    return {".".join(f.relative_to(directory).with_suffix("").parts): r for f, r in zip(files, found, strict=True)}
