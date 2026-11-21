"""Parse a PyTorch source tree into declarations: a statement part and a proof part for each class or function.

Paper: Supplementary Information, computer vision, "Statement and proof of a model". A declaration is a top-level
class or function. For a class the statement S is the class header, ``__init__`` and the methods reachable only from
``__init__``; the proof P is ``forward`` and the methods reachable from it. A function has no statement of its own: the
whole function counts as proof, S being 0 (its signature tokens are part of P). The written length of a part is its
number of tokens, a dotted name counting as one token like a Lean name.
Source files are parsed, never executed or imported.
"""

from __future__ import annotations

import ast
import hashlib
import io
import keyword
import logging
import os
import re
import tokenize
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Directories whose files are not part of a development.
SKIP = re.compile(r"(^|/)(tests?|docs?|\.git|build|dist|__pycache__|node_modules|site-packages)(/|$)")
# Copied-in third-party code: declarations below these directories count as existing results.
VENDOR = re.compile(
    r"(^|/)(third_party|thirdparty|third-party|external|externals|vendor|vendors|deps|submodules?|"
    r"timm|mmcv|mmdet|mmseg|mmengine|detectron2|torchvision|segment_anything|sam2|transformers|diffusers|"
    r"open_clip|clip|dinov2|pytorch3d|taming|ldm|stable_diffusion)(/|$)",
    re.I,
)
MAX_FILE_BYTES = 2_000_000
INIT_METHOD = "__init__"
# Entry points of the proof; a class without any of them takes all its other methods as the proof.
FLOW_METHODS = {"forward", "__call__", "forward_features", "forward_train", "forward_test", "simple_test"}
ATTRIBUTE_ADDERS = ("append", "extend", "insert", "add_module", "add")
LOCAL_ALIAS_DEPTH = 6
KEYWORDS = set(keyword.kwlist)


@dataclass(slots=True)
class Declaration:
    """One class or function with its two written lengths and the names its parts mention."""

    is_class: bool
    name: str
    module: str
    statement: int  # |S|w of this declaration alone
    proof: int  # |P|w of this declaration alone
    total: int  # tokens of the whole declaration
    statement_names: list[str]
    proof_names: list[str]
    bases: list[str]
    fingerprint: str  # hash of the token sequence with names and literals renamed (a Type-2 clone key)
    vendored: bool
    imports: dict[str, str]  # first name component -> fully qualified name, for the names the parts mention
    star_imports: list[str]


@dataclass(slots=True)
class Scan:
    declarations: list[Declaration] = field(default_factory=list)
    torch_files: int = 0  # files that import torch


def _strip_docstrings(tree: ast.Module) -> ast.Module:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Module):
            body = node.body
            first = body[0] if body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def _tokens(source: str) -> list[tuple[int, str]]:
    """Tokens of a source text; a dotted name and a whole f-string each count as one token."""
    out: list[tuple[int, str]] = []
    try:
        stream = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):
        return out
    ignored = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
    }
    fstring_depth = 0
    for tok in stream:
        if tok.type == tokenize.FSTRING_START:
            fstring_depth += 1
            if fstring_depth == 1:
                out.append((tokenize.STRING, tok.string))
            continue
        if tok.type == tokenize.FSTRING_END:
            fstring_depth -= 1
            continue
        if fstring_depth or tok.type in ignored:
            continue
        if tok.type == tokenize.NAME and len(out) >= 2 and out[-1][1] == "." and out[-2][0] == tokenize.NAME:
            out.pop()
            previous = out.pop()
            out.append((tokenize.NAME, previous[1] + "." + tok.string))
        else:
            out.append((tok.type, tok.string))
    return out


def _token_count(node: ast.AST) -> int:
    return len(_tokens(ast.unparse(node)))


def _fingerprint(node: ast.AST) -> tuple[str, int]:
    """Hash of the token sequence with every name and literal renamed, and the token count."""
    toks = _tokens(ast.unparse(node))
    names: dict[str, str] = {}
    renamed: list[str] = []
    for kind, text in toks:
        if kind == tokenize.NAME and text not in KEYWORDS:
            renamed.append(names.setdefault(text, f"v{len(names)}"))
        elif kind == tokenize.STRING:
            renamed.append("S")
        elif kind == tokenize.NUMBER:
            renamed.append("N")
        else:
            renamed.append(text)
    return hashlib.md5(" ".join(renamed).encode()).hexdigest()[:16], len(toks)


def _dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _names_in(node: ast.AST) -> list[str]:
    """Every dotted name read inside the node, in its longest form."""
    out: list[str] = []

    class Visitor(ast.NodeVisitor):
        def visit_Attribute(self, node: ast.Attribute) -> None:
            dotted = _dotted(node)
            if dotted:
                out.append(dotted)
            else:
                self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            out.append(node.id)

    Visitor().visit(node)
    return out


def _self_refs(node: ast.AST) -> set[str]:
    return {d.split(".")[1] for d in _names_in(node) if d.startswith("self.")}


def _scan_class(cls: ast.ClassDef) -> tuple[int, int, list[str], list[str], list[str]]:
    """Statement length, proof length, statement names, proof names and bases of a class."""
    methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef | ast.AsyncFunctionDef)}

    def reachable(starts: list[str]) -> set[str]:
        seen: set[str] = set()
        stack = [s for s in starts if s in methods]
        while stack:
            m = stack.pop()
            if m in seen:
                continue
            seen.add(m)
            stack += [r for r in _self_refs(methods[m]) if r in methods and r not in seen]
        return seen

    statement_methods = reachable([INIT_METHOD])
    flow = [m for m in methods if m in FLOW_METHODS] or [m for m in methods if m != INIT_METHOD]
    proof_methods = reachable(flow) - {INIT_METHOD}

    # What a constructor stores in ``self.x`` or in a local list stands for the modules the proof later calls.
    attribute: dict[str, set[str]] = {}
    local: dict[str, set[str]] = {}
    dynamic: set[str] = set()

    def rhs_names(value: ast.AST) -> set[str]:
        out: set[str] = set()
        for x in _names_in(value):
            if x.startswith("self."):
                helper = x.split(".")[1]
                if helper in methods:
                    out.update(y for y in _names_in(methods[helper]) if not y.startswith("self."))
            else:
                out.add(x)
        return out

    def store(target: str, names: set[str]) -> None:
        if target.startswith("self."):
            attribute.setdefault(target.split(".")[1], set()).update(names)
        elif "." not in target:
            local.setdefault(target, set()).update(names)

    for method in statement_methods:
        for n in ast.walk(methods[method]):
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(n, ast.Assign):
                targets, value = n.targets, n.value
            elif isinstance(n, ast.AnnAssign) and n.value is not None or isinstance(n, ast.AugAssign):
                targets, value = [n.target], n.value
            if value is not None:
                for t in targets:
                    d = _dotted(t) if isinstance(t, ast.Attribute | ast.Name) else None
                    if d:
                        store(d, rhs_names(value))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ATTRIBUTE_ADDERS:
                d = _dotted(n.func.value)
                added: set[str] = set()
                for arg in n.args:
                    added |= rhs_names(arg)
                if d:
                    store(d, added)
                if n.func.attr == "add_module":
                    dynamic |= added
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "setattr":
                for arg in n.args[2:]:
                    dynamic |= rhs_names(arg)

    def expand(names: set[str], depth: int = 0) -> set[str]:
        out: set[str] = set()
        for x in names:
            if x in local and depth < LOCAL_ALIAS_DEPTH:
                out |= expand(local[x], depth + 1)
            out.add(x)
        return out

    attribute = {k: expand(v) for k, v in attribute.items()}
    dynamic = expand(dynamic)
    header = ast.ClassDef(
        name=cls.name, bases=cls.bases, keywords=cls.keywords, body=[ast.Pass()], decorator_list=[], type_params=[]
    )
    statement = _token_count(header) + sum(_token_count(methods[m]) for m in statement_methods)
    proof = sum(_token_count(methods[m]) for m in proof_methods)
    bases = [ast.unparse(b) for b in cls.bases]
    statement_names = list(bases)
    for m in statement_methods:
        statement_names += _names_in(methods[m])
    proof_names: list[str] = []
    for m in proof_methods:
        proof_names += _names_in(methods[m])
        for a in _self_refs(methods[m]):
            proof_names += list(attribute.get(a, ()))
    proof_names += list(dynamic)

    def clean(names: list[str]) -> list[str]:
        return sorted({x for x in names if not x.startswith("self") and x not in ("super", "cls") and x not in local})

    return statement, proof, clean(statement_names), clean(proof_names), bases


def _scan_function(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[list[str], list[str], str, int]:
    fingerprint, total = _fingerprint(fn)
    statement_names = set(_names_in(fn.args)) | (set(_names_in(fn.returns)) if fn.returns else set())
    proof_names = {x for b in fn.body for x in _names_in(b)}
    return sorted(statement_names), sorted(proof_names), fingerprint, total


def _module_path(relative_dir: str, filename: str) -> str:
    path = os.path.join(relative_dir, filename)[:-3].replace(os.sep, ".")
    return path.removesuffix(".__init__")


def _file_imports(tree: ast.Module, module: str, filename: str) -> tuple[dict[str, str], list[str], bool]:
    """Import map (local name -> qualified name), star-import sources, and whether the file imports torch."""
    imports: dict[str, str] = {}
    stars: list[str] = []
    uses_torch = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                imports[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                uses_torch |= a.name.split(".")[0] == "torch"
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                package = module.split(".")
                keep = len(package) - n.level + (1 if filename.startswith("__init__") else 0)
                base = ".".join(package[: max(0, keep)] + ([base] if base else []))
            uses_torch |= base.split(".")[0] == "torch"
            for a in n.names:
                if a.name == "*":
                    stars.append(base)
                else:
                    imports[a.asname or a.name] = base + "." + a.name if base else a.name
    return imports, stars, uses_torch


def scan_tree(root: str, *, all_vendored: bool = False) -> Scan:
    """Declarations of every Python file below ``root``; ``all_vendored`` marks them all as existing results."""
    scan = Scan()
    for dirpath, dirnames, filenames in os.walk(root):
        relative = os.path.relpath(dirpath, root)
        relative = "" if relative == "." else relative
        if SKIP.search(relative):
            dirnames[:] = []
            continue
        dirnames.sort()
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            path = os.path.join(dirpath, filename)
            try:
                if os.path.getsize(path) > MAX_FILE_BYTES:
                    continue
                with open(path, encoding="utf8", errors="ignore") as handle:
                    tree = _strip_docstrings(ast.parse(handle.read()))
            except (SyntaxError, ValueError, RecursionError, MemoryError, OSError):
                continue
            module = _module_path(relative, filename)
            imports, stars, uses_torch = _file_imports(tree, module, filename)
            scan.torch_files += uses_torch
            vendored = all_vendored or bool(VENDOR.search(relative))
            for node in tree.body:
                decl = _declaration(node, module, vendored, imports, stars)
                if decl is not None:
                    scan.declarations.append(decl)
    return scan


def _declaration(node: ast.stmt, module: str, vendored: bool, imports: dict[str, str], stars: list[str]) -> Declaration | None:
    try:
        if isinstance(node, ast.ClassDef):
            statement, proof, s_names, p_names, bases = _scan_class(node)
            fingerprint, total = _fingerprint(node)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            s_names, p_names, fingerprint, total = _scan_function(node)
            statement, proof = 0, total
            bases = []
        else:
            return None
    except Exception:  # noqa: BLE001 - arbitrary third-party source: a declaration that cannot be unparsed is skipped
        return None
    used = {y.split(".")[0] for y in s_names + p_names}
    return Declaration(
        is_class=isinstance(node, ast.ClassDef),
        name=node.name,
        module=module,
        statement=statement,
        proof=proof,
        total=total,
        statement_names=s_names,
        proof_names=p_names,
        bases=bases,
        fingerprint=fingerprint,
        vendored=vendored,
        imports={x: imports[x] for x in used if x in imports},
        star_imports=stars,
    )
