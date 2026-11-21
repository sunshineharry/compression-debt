"""The four written and unfolded lengths of a PyTorch module, from the declarations of its repository and libraries.

Paper: Supplementary Information, computer vision, "Lengths"; same definitions as the main text, with the statement
read from ``__init__`` and the proof from ``forward``.

|S|w  the statement tokens this declaration writes.
|S|u  |S|w plus the statements of the declarations in its statement cone, each counted once.
|P|w  this declaration's proof plus statement and proof of the declarations in its proof cone that the development
      itself wrote, each counted once.
|P|u  this declaration's proof plus statement and proof of every declaration in its proof cone.
Code copied in or imported from a library is an existing result: it is unfolded in |S|u and |P|u but not written
in |S|w and |P|w. Compiled PyTorch built-ins have no declaration; their name counts as one token.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ctd.measure.pytorch.declarations import Declaration

# Root classes that are not the model of a paper: losses, data handling, training scaffolding.
NOT_A_MODEL = re.compile(
    r"(loss|entropy|^ce$|criterion|dataset|dataloader|sampler|metric|discriminator|optimizer|scheduler|hook|trainer"
    r"|config|logger|meter|evaluator|^test|^dummy|mock|wrapper$|^base)",
    re.I,
)
# Auxiliary networks that are not the paper's own model when a better candidate exists.
AUXILIARY = re.compile(
    r"(inception|lpips|pnet|perceptual|vgg|alexnet|squeezenet|featureextract|^head|head$|attacker|defense)", re.I
)
MODULE_BASES = {"Module", "LightningModule", "BaseModule", "Sequential", "ModuleList", "ModuleDict", "PreTrainedModel"}
OTHER_FRAMEWORKS = {
    "megengine", "flax", "jittor", "tensorflow", "tf", "paddle", "mindspore", "keras", "oneflow", "haiku", "equinox",
    "mxnet", "chainer", "dygraph",
}  # fmt: skip
MAX_BASE_DEPTH = 12
MIN_NAME_KEY = 3  # shortest repository or paper-acronym key that can identify the main model by name

Node = tuple[str, int]  # ("repo", index) or (library top package, index)


class _Index:
    """Declarations of one scope, looked up by name and module."""

    def __init__(self, declarations: list[Declaration]) -> None:
        self.declarations = declarations
        self.by_name: dict[str, list[int]] = {}
        self.by_module_name: dict[tuple[str, str], int] = {}
        for i, d in enumerate(declarations):
            self.by_name.setdefault(d.name, []).append(i)
            self.by_module_name[(d.module, d.name)] = i

    def find(self, name: str, module_hint: str | None) -> int | None:
        candidates = self.by_name.get(name)
        if not candidates:
            return None
        if not module_hint:
            return candidates[0] if len(candidates) == 1 else None
        if (module_hint, name) in self.by_module_name:
            return self.by_module_name[(module_hint, name)]
        # Otherwise the candidate whose module path shares the longest tail with the hint.
        hint = module_hint.split(".")
        best, best_score = None, -1
        for i in candidates:
            score = 0
            for a, b in zip(reversed(hint), reversed(self.declarations[i].module.split(".")), strict=False):
                if a != b:
                    break
                score += 1
            if score > best_score:
                best, best_score = i, score
        return best


class Graph:
    """Declarations of a repository and its libraries with the names they mention resolved to declarations."""

    def __init__(self, repository: list[Declaration], libraries: dict[str, list[Declaration]]) -> None:
        self.repository = _Index(repository)
        self.libraries = {top: _Index(d) for top, d in libraries.items()}
        self._top_directories = {d.module.split(".")[0] for d in repository}
        self._edges: dict[Node, tuple[set[Node], set[Node]]] = {}

    def _scope(self, scope: str) -> _Index:
        return self.repository if scope == "repo" else self.libraries[scope]

    def declaration(self, node: Node) -> Declaration:
        return self._scope(node[0]).declarations[node[1]]

    def resolve(self, name: str, d: Declaration, scope: str) -> Node | None:
        """The declaration a name written in ``d`` refers to; ``X.from_pretrained`` is read from the right."""
        parts = name.split(".")
        root = parts[0]
        own = self._scope(scope)
        if root in d.imports:
            full = (d.imports[root] + ("." + ".".join(parts[1:]) if len(parts) > 1 else "")).split(".")
            top = full[0]
            for j in range(len(full) - 1, 0, -1):
                last, hint = full[j], ".".join(full[:j])
                if scope == "repo" and not (top in self.libraries and top not in self._top_directories):
                    i = self.repository.find(last, hint)
                    if i is not None:
                        return ("repo", i)
                if top in self.libraries:
                    i = self.libraries[top].find(last, hint)
                    if i is not None:
                        return (top, i)
                if scope != "repo" and top == scope:
                    i = own.find(last, hint)
                    if i is not None:
                        return (scope, i)
            if len(full) == 1:
                i = own.find(full[0], None)
                return (scope, i) if i is not None else None
            return None
        i = own.by_module_name.get((d.module, root))
        if i is not None:
            return (scope, i)
        if d.star_imports:
            i = own.find(root, None)
            if i is not None:
                return (scope, i)
        return None

    def edges(self, node: Node) -> tuple[set[Node], set[Node]]:
        """Declarations named in the statement and in the proof of ``node``."""
        if node not in self._edges:
            d = self.declaration(node)
            statement, proof = set(), set()
            for target, names in ((statement, d.statement_names), (proof, d.proof_names)):
                for n in names:
                    r = self.resolve(n, d, node[0])
                    if r and r != node:
                        target.add(r)
            self._edges[node] = (statement, proof)
        return self._edges[node]

    def cone(self, starts: set[Node], follow_statements_of_proof: bool) -> set[Node]:
        """Everything reachable from ``starts``; the proof cone also follows the statements of what it reaches."""
        seen: set[Node] = set()
        stack = list(starts)
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            statement, proof = self.edges(n)
            stack += [x for x in (statement | proof if follow_statements_of_proof else statement) if x not in seen]
        return seen


@dataclass(frozen=True, slots=True)
class ModuleLengths:
    name: str
    module: str
    index: int
    is_root: bool  # no other module of the repository calls it
    statement_written: int
    statement_unfolded: int
    proof_written: int
    proof_unfolded: int


def _lengths(g: Graph, i: int, existing: set[int]) -> tuple[int, int, int, int]:
    node: Node = ("repo", i)
    d = g.declaration(node)
    statement_edges, proof_edges = g.edges(node)
    statement_cone = g.cone(statement_edges, False) - {node}
    proof_cone = g.cone(proof_edges, True) - {node}

    def written(v: Node) -> bool:
        return v[0] == "repo" and v[1] not in existing

    def whole(v: Node) -> int:
        x = g.declaration(v)
        return x.statement + x.proof

    sw = d.statement
    su = sw + sum(g.declaration(v).statement for v in statement_cone)
    pw = d.proof + sum(whole(v) for v in proof_cone if written(v))
    pu = d.proof + sum(whole(v) for v in proof_cone)
    return sw, su, pw, pu


def _is_module(g: Graph, node: Node, memo: dict[Node, bool], depth: int = 0) -> bool:
    """Whether the base-class chain of a class reaches ``torch.nn.Module`` (not a dataset or another framework)."""
    if node in memo:
        return memo[node]
    memo[node] = False
    d = g.declaration(node)
    if not d.is_class or depth > MAX_BASE_DEPTH:
        return False
    for base in d.bases:
        if base.split(".")[-1].split("[")[0] in MODULE_BASES:
            full = d.imports.get(base.split(".")[0], base)
            if full.split(".")[0] in OTHER_FRAMEWORKS:
                continue
            memo[node] = True
            return True
        r = g.resolve(base, d, node[0])
        if r and _is_module(g, r, memo, depth + 1):
            memo[node] = True
            return True
    return False


def module_lengths(
    repository: list[Declaration], libraries: dict[str, list[Declaration]], existing: set[int]
) -> list[ModuleLengths]:
    """Lengths of every module the development wrote itself; ``existing`` are declarations that are existing results."""
    g = Graph(repository, libraries)
    existing = existing | {i for i, d in enumerate(repository) if d.vendored}
    memo: dict[Node, bool] = {}
    modules = {i for i in range(len(repository)) if _is_module(g, ("repo", i), memo)}
    called: set[int] = set()
    for i in modules:
        statement, proof = g.edges(("repo", i))
        called |= {v[1] for v in statement | proof if v[0] == "repo"}
    rows = []
    for i in sorted(modules):
        if i in existing:
            continue
        sw, su, pw, pu = _lengths(g, i, existing)
        if min(sw, su, pw, pu) <= 0:
            continue  # a length of zero has no logarithm: the module is not a result with a coordinate
        rows.append(ModuleLengths(repository[i].name, repository[i].module, i, i not in called, sw, su, pw, pu))
    return rows


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def main_module(rows: list[ModuleLengths], repository: str, title: str) -> ModuleLengths | None:
    """The paper's main model: written by the development, called by no other module, not an auxiliary network.

    A module named like the repository or the paper's acronym is preferred; among the candidates the one with the
    longest written proof.
    """
    roots = [r for r in rows if r.is_root and not NOT_A_MODEL.search(r.name)]
    if not roots:
        return None
    keys = {_key(repository.split("/")[-1])}
    head = title.split(":")[0]
    if len(head) < 24:
        keys.add(_key(head))
    keys = {k for k in keys if len(k) >= MIN_NAME_KEY}
    named = [r for r in roots if any(k in _key(r.name) or (len(_key(r.name)) >= 4 and _key(r.name) in k) for k in keys)]
    if named:
        return max(named, key=lambda r: r.proof_written)
    primary = [r for r in roots if not AUXILIARY.search(r.name)]
    return max(primary or roots, key=lambda r: r.proof_written)
