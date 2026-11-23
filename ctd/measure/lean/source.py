"""Theorems found in the source text of any version of a file, without a compiled index.

Paper: Methods, "Revision of proofs". Earlier versions of Mathlib and of the OpenAI release have no .ilean files at hand, so
a theorem is located by its name in the text. The counts follow the same rules as the written lengths (``tokens``): comments
removed, the same tokens, the statement cut from the proof at the first top-level ``:=``, ``where`` or line-initial ``|``.
A declaration runs to the next command that is indented no deeper than it (``ilean.TOPCMD``), as for old .ilean formats.
"""

from __future__ import annotations

import bisect
import re

from ctd.measure.lean.ilean import TOPCMD
from ctd.measure.lean.tokens import ntok, split_point, strip_comments

MODIFIERS = r"(?:@\[[^\n]*?\]\s*)*(?:(?:private|protected|noncomputable|nonrec|partial|unsafe|scoped|public|meta)\s+)*"
# theorem, lemma, or instance with a written name (a Mathlib instance of a proposition is a theorem too)
HEAD = re.compile(
    r"(?m)^([ \t]*)" + MODIFIERS + r"(theorem|lemma|instance)\s+(?:\(priority\s*:=[^)]*\)\s*)?(«[^»]*»|[^\s:({\[⦃]+)"
)


class Source:
    """One file's comment-free text with its lines; parsed once, searched for many names."""

    def __init__(self, text: str):
        self.code = strip_comments(text)
        self.lines = self.code.split("\n")
        self.starts = [0]
        for line in self.lines[:-1]:
            self.starts.append(self.starts[-1] + len(line) + 1)
        self.command = [bool(t.strip()) and bool(TOPCMD.match(t.lstrip(" \t"))) for t in self.lines]
        self.heads = list(HEAD.finditer(self.code))

    def count(self, head: re.Match) -> tuple[int, int]:
        """Written length of the statement and of the bare proof of the declaration that ``head`` starts."""
        li = bisect.bisect_right(self.starts, head.start(2)) - 1
        indent = len(self.lines[li]) - len(self.lines[li].lstrip(" \t"))
        end = len(self.code)
        for k in range(li + 1, len(self.lines)):
            if self.command[k] and len(self.lines[k]) - len(self.lines[k].lstrip(" \t")) <= indent:
                end = self.starts[k]
                break
        # split_point looks back only to the previous line break, so the text from the declaration's line suffices
        line_start = self.starts[li]
        cut = line_start + split_point(self.code[line_start:end], head.end() - line_start)
        return ntok(self.code[head.end() : cut]), ntok(self.code[cut:end])

    def find(self, full_name: str) -> tuple[int, int] | None:
        """(statement, bare proof) of the theorem written under the longest suffix of ``full_name``; None if there is none."""
        parts = full_name.split(".")
        suffixes = {".".join(parts[k:]) for k in range(len(parts))}
        best = None
        for m in self.heads:
            written = m.group(3).strip("«»")
            if written in suffixes and (best is None or len(written) > len(best.group(3).strip("«»"))):
                best = m
        return self.count(best) if best else None

    def theorems(self) -> list[tuple[str, int, int, int]]:
        """Every theorem and lemma of the file: written name, occurrence of that name in the file, statement, bare proof."""
        seen: dict[str, int] = {}
        out = []
        for m in self.heads:
            if m.group(2) == "instance":
                continue
            written = m.group(3)
            k = seen.get(written, 0)
            seen[written] = k + 1
            out.append((written, k, *self.count(m)))
        return out
