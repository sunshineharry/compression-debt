"""Lean source text: comments, tokens, and the split of a declaration into statement and proof.

Paper: Methods, "Written and unfolded lengths". Source is cut into tokens by Lean's lexical rules and every name counts
as one token; comments do not count. The statement of a declaration is the text after its name up to the first top-level
``:=``, ``where`` or pattern-matching ``|``; the proof is the rest of the declaration.
"""

import re

TOK = re.compile(r"«[^»]*»|\"(?:\\.|[^\"\\])*\"|[\w'!?₀-₉ₐ-ₜᵢ-ᵪ.]+|:=|=>|->|<;>|<\||\|>|[^\s\w]")


def strip_comments(s):
    """Replace comments by blanks of equal length, so that indices stay valid."""
    out, i, n, depth = [], 0, len(s), 0
    while i < n:
        if s.startswith("/-", i):
            depth += 1
            out.append("  ")
            i += 2
            continue
        if depth and s.startswith("-/", i):
            depth -= 1
            out.append("  ")
            i += 2
            continue
        if depth:
            out.append("\n" if s[i] == "\n" else " ")
            i += 1
            continue
        if s.startswith("--", i):
            j = s.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
            continue
        if s[i] == '"':
            j = i + 1
            while j < n and s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            out.append(s[i : j + 1])
            i = j + 1
            continue
        out.append(s[i])
        i += 1
    return "".join(out)


def ntok(s):
    return len(TOK.findall(s))


OPEN, CLOSE = "([{⟨⦃⟦", ")]}⟩⦄⟧"


def split_point(code, start):
    """Index of the first top-level ``:=``, ``where`` or line-initial ``|`` after ``start`` in comment-free code."""
    d, i, n = 0, start, len(code)
    while i < n:
        c = code[i]
        if c in OPEN:
            d += 1
        elif c in CLOSE:
            d = max(d - 1, 0)
        elif d == 0:
            if code.startswith(":=", i):
                return i
            if (
                code.startswith("where", i)
                and not (code[i - 1 : i].isalnum() or code[i - 1 : i] in "_.'")
                and not (code[i + 5 : i + 6].isalnum() or code[i + 5 : i + 6] in "_'")
            ):
                return i
            if c == "|" and code[i + 1 : i + 2] != "|" and code[:i].rstrip(" \t").endswith("\n"):
                return i
        i += 1
    return n
