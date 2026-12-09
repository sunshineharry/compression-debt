"""Lean source text: comments, tokens, commands, declaration heads, scopes, imports, and the statement/proof split.

Paper: Methods, "Written and unfolded lengths" and "Revision of proofs". Comments do not count. A name, a literal and each of
``:=``, ``=>``, ``->``, ``<;>``, ``<|``, ``|>`` is one token; any other symbol is one token per character. The statement of a
declaration is the text after its name up to the first top-level ``:=``, ``where`` or match-arm ``|``; the proof is the rest."""

import bisect
import re
from collections import Counter
from itertools import accumulate

TOK = re.compile(r"«[^»]*»|\"(?:\\.|[^\"\\])*\"|[\w'!?₀-₉ₐ-ₜᵢ-ᵪ.]+|:=|=>|->|<;>|<\||\|>|[^\s\w]")
# a character literal follows no name character (``h'`` is a name); up to two characters keep a mistyped '--' a literal
_CHAR = r"(?<![\w'!?])'(?:\\(?:x\w\w|u\{\w+\}|.)|[^'\\\n]){1,2}'"
_LITERAL = rf'"(?:\\.|[^"\\])*"|«[^»]*»|{_CHAR}'
_COMMENT, _NESTED = re.compile(rf"/-|--|{_LITERAL}", re.S), re.compile(r"/-|-/")
OPEN, CLOSE = frozenset("([{⟨⦃⟦"), frozenset(")]}⟩⦄⟧")
# a line-initial ``|`` followed by a blank opens a match arm; ``|x - y|`` is an absolute value
_SPLIT = re.compile(rf"{_LITERAL}|:=|(?<![\w.'])where(?![\w'])|(?m:^[ \t]*\|(?=\s|\Z))|[([{{⟨⦃⟦)\]}}⟩⦄⟧]", re.S)

DECL_KEYWORDS = ("theorem", "lemma", "def", "abbrev", "opaque", "irreducible_def", "instance", "structure", "class")
DECL_KEYWORDS += ("inductive", "coinductive", "axiom", "example")
MODIFIER_KEYWORDS = ("private", "protected", "noncomputable", "nonrec", "partial", "unsafe", "scoped", "local", "public", "meta")
_END = r"(?![\w'!?.])"  # a keyword does not begin a longer name (``classical``, ``def_foo``, ``section_1``)
TOPCMD = re.compile(
    r"@\[|#\w|(?:register|declare)_\w|(?:end|namespace|section|mutual|variable|universe|open|export|attribute|notation3?|prefix|"
    r"infix[lr]?|postfix|macro(?:_rules)?|syntax|elab(?:_rules)?|set_option|deriving|alias|(?:builtin_)?initialize|add_decl_doc|"
    r"initialize_simps_projections|compile_inductive|run_cmd|run_meta|library_note|assert_not_exists|proof_wanted|grind_pattern|"
    r"(?:builtin_|d)?simproc(?:_decl)?|unif_hint|omit|include|seal|unseal|suppress_compilation|"
    rf"{'|'.join(DECL_KEYWORDS + MODIFIER_KEYWORDS)}){_END}"
)
MODIFIERS = rf"(?:@\[(?:[^\[\]]|\[[^\[\]]*\])*\]\s*)*(?:(?:{'|'.join(MODIFIER_KEYWORDS)})\s+)*"
NAME = r"(?:«[^»]*»|[^\s:({\[⦃.«]+)(?:\.(?:«[^»]*»|[^\s:({\[⦃.«]+))*"
_SCOPE = re.compile(rf"(?m)^[ \t]*{MODIFIERS}(?P<scope>namespace|section|mutual|end){_END}[ \t]*(?P<arg>{NAME})?")
_IMPORT = re.compile(rf"(?m)^[ \t]*(?:public\s+)?(?:meta\s+)?import\s+(?:all\s+)?({NAME})")
_SIMP = re.compile(r"[\s,\[]simps?\b")
_PLAIN = str.maketrans("", "", "«»")  # «name» is name


def _head(keywords: tuple[str, ...]) -> re.Pattern[str]:
    """Attributes, modifiers, keyword and (optional) written name of a declaration; universe parameters ``.{u}`` follow."""
    name = rf"(?:\s+(?:\(priority\s*:=[^)]*\)\s*)?(?P<name>{NAME})(?:\.\{{[^}}]*\}})?)?"
    return re.compile(rf"(?m)^[ \t]*(?P<mods>{MODIFIERS})(?P<kw>{'|'.join(keywords)}){_END}{name}")


DECLARATION, _HEADER = _head(DECL_KEYWORDS), _head((*DECL_KEYWORDS, "alias"))


def strip_comments(s: str) -> str:
    """``s`` with every comment (nested ``/- -/``, ``--``) blanked except its line breaks, so that indices stay valid."""
    out, i = [], 0
    while m := _COMMENT.search(s, i):
        start, end = m.start(), m.end()
        if m.group() == "--":
            end = s.find("\n", start)
            end = len(s) if end < 0 else end
        elif m.group() == "/-":
            depth = 1
            while depth and (k := _NESTED.search(s, end)):
                depth, end = depth + (1 if k.group() == "/-" else -1), k.end()
            end = len(s) if depth else end
        else:  # a literal or a «name» stays as it is
            out.append(s[i:end])
            i = end
            continue
        out += [s[i:start], re.sub(r"[^\n]", " ", s[start:end])]
        i = end
    return "".join([*out, s[i:]])


def ntok(s: str) -> int:
    return len(TOK.findall(s))


def split_point(code: str, start: int, end: int | None = None) -> int:
    """Index of the first top-level ``:=``, ``where`` or match-arm ``|`` in comment-free ``code[start:end]``, else ``end``."""
    end, depth = len(code) if end is None else end, 0
    for m in _SPLIT.finditer(code, start, end):
        if (t := m.group()) in OPEN:
            depth += 1
        elif t in CLOSE:
            depth = max(depth - 1, 0)
        elif depth == 0 and (t in (":=", "where") or t[-1] == "|"):
            return m.end() - 1 if t[-1] == "|" else m.start()
    return end


def command_indents(lines: list[str]) -> list[int | None]:
    """Indent of every line that starts a command (``TOPCMD``); None for the other lines."""
    return [len(t) - len(s) if TOPCMD.match(s := t.lstrip(" \t")) else None for t in lines]


def block_end(commands: list[int | None], first: int, indent: int) -> int:
    """First line from ``first`` on that starts a command indented at most ``indent``; ``len(commands)`` if none does."""
    return next((k for k in range(first, len(commands)) if (c := commands[k]) is not None and c <= indent), len(commands))


def parse_imports(text: str) -> list[str]:
    """Modules a Lean file imports (``public``, ``meta`` and ``all`` allowed), with «» dropped from their names."""
    return [m.translate(_PLAIN) for m in _IMPORT.findall(strip_comments(text))]


def extract_header_info(before_decl: str, decl_text: str) -> tuple[str, bool]:
    """Keyword of the last head whose keyword is in ``decl_text`` (its attributes may precede it) and whether one of its own
    attributes is ``simp`` or ``simps``; ``("", False)`` for a declaration without a head (a notation, an option)."""
    heads = [m for m in _HEADER.finditer(before_decl + decl_text) if m.start("kw") >= len(before_decl)]
    head = max(heads, key=lambda m: m.start(), default=None)
    return (head["kw"], bool(_SIMP.search(head["mods"]))) if head else ("", False)


class Source:
    """A file without index (an earlier version); a declaration runs to the next command indented no deeper than its head."""

    def __init__(self, text: str) -> None:
        self.code = strip_comments(text)
        lines = self.code.split("\n")
        self.starts = list(accumulate((len(t) + 1 for t in lines[:-1]), initial=0))
        self.commands = command_indents(lines)
        self.heads: list[tuple[str, str, re.Match[str]]] = []  # (full name, name as written without «» and _root_, head)
        stack: list[str] = []  # namespace components; "" for a section or a mutual block
        for m in sorted([*_SCOPE.finditer(self.code), *DECLARATION.finditer(self.code)], key=lambda m: m.start()):
            if m.re is DECLARATION and m["kw"] in ("theorem", "lemma", "instance") and m["name"]:
                short = m["name"].translate(_PLAIN).removeprefix("_root_.")
                full = short if m["name"].startswith("_root_.") else ".".join([*filter(None, stack), short])
                self.heads.append((full, short, m))
            elif m.re is _SCOPE:
                parts = [p.translate(_PLAIN) for p in re.findall(r"«[^»]*»|[^.]+", m["arg"])] if m["arg"] else [""]
                if m["scope"] == "end":
                    del stack[max(len(stack) - len(parts), 0) :]
                else:
                    stack += parts if m["scope"] == "namespace" else [""] * len(parts)

    def count(self, head: re.Match[str]) -> tuple[int, int]:
        """Written length of the statement and of the bare proof of the declaration that ``head`` starts."""
        indent = len(head[0]) - len(head[0].lstrip())
        last = block_end(self.commands, bisect.bisect_right(self.starts, head.start("kw")), indent)
        end = self.starts[last] if last < len(self.starts) else len(self.code)
        cut = split_point(self.code, head.end(), end)
        return ntok(self.code[head.end() : cut]), ntok(self.code[cut:end])

    def find(self, full_name: str) -> tuple[int, int] | None:
        """(statement, bare proof) of the theorem ``full_name``: the head whose namespace and written name make that name,
        else the only head written as its longest suffix (``export``, ``_root_``, macros); None if there is neither."""
        target = full_name.translate(_PLAIN)
        if exact := [m for full, _, m in self.heads if full == target]:
            return self.count(exact[0])
        suffixes = {target.split(".", k)[-1] for k in range(target.count(".") + 1)}
        hits = [(len(short), m) for _, short, m in self.heads if short in suffixes]
        best = max((n for n, _ in hits), default=0)
        longest = [m for n, m in hits if n == best]
        return self.count(longest[0]) if len(longest) == 1 else None

    def theorems(self) -> list[tuple[str, int, int, int]]:
        """Every theorem and lemma: written name, occurrence of that name in the file, statement and bare proof lengths."""
        seen: Counter[str] = Counter()
        out = []
        for m in (m for _, _, m in self.heads if m["kw"] != "instance"):
            out.append((m["name"], seen[m["name"]], *self.count(m)))
            seen[m["name"]] += 1
        return out
