"""The supporting declarations of the AI main theorems, and the release's own definitions in their statements.

Paper: Supplementary Appendix H (written proof length and supporting lemmas); Results, "Compression debt of the main
theorems written by AI authors" (93% of the supporting declarations support only one main theorem).

The supporting declarations of a main theorem are R(i) of Eq. (written), as ``coordinates.lengths`` reaches them. The
definitions that a statement uses are reached from the names written in the statement through declarations introduced
by a definition keyword only. A paper of the release is its folder OAI/<area>/<paper>.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctd import tables
from ctd.analysis.coordinates import lengths
from ctd.analysis.coordinates.coordinates import log_length
from ctd.statistics import median, weighted_median
from ctd.workdir import Workdir

DEFINITION_KEYWORDS = {"def", "abbrev", "structure", "class", "inductive", "opaque", "irreducible_def", "instance"}


def run(work: Workdir, a: pd.DataFrame) -> dict:
    """``a``: the AI main theorems with coordinates (name, paper, S_w, W)."""
    graph = lengths.library_graph(work, "openai")
    keyword = (
        tables.read(tables.DECLARATION_HEADERS, work.tables, filters=[("library", "==", "openai")]).set_index("name").keyword
    )
    is_definition = lambda n: keyword.get(n, "") in DEFINITION_KEYWORDS  # noqa: E731
    size = (graph.declarations.s_tok + graph.declarations.p_tok).to_dict()
    supporters: dict[str, list[str]] = {}
    rows = []
    for name, paper, s_w, written in zip(a.name, a.paper, a.S_w, a.W, strict=True):
        support = lengths.supporting(graph, name)
        recomputed = int(graph.declarations.p_tok[name]) + sum(size[v] for v in support)
        for v in support:
            supporters.setdefault(v, []).append(paper)
        definitions = lengths.statement_definitions(graph, name, is_definition)
        rows.append((name, recomputed, written, s_w, len(definitions), s_w + sum(size[v] for v in definitions)))
    t = pd.DataFrame(rows, columns=["name", "recomputed", "W", "S_w", "definitions", "S_w_with_definitions"])
    ones = np.ones(len(t))
    return {
        "supporting_declarations": len(supporters),
        "support_one_main_theorem": float(np.mean([len(p) == 1 for p in supporters.values()])),
        "support_one_paper": float(np.mean([len(set(p)) == 1 for p in supporters.values()])),
        "statement_uses_definitions": float((t.definitions > 0).mean()),
        "definitions_median": median(t.definitions),
        "statement_median": weighted_median(t.S_w.values.astype(float), ones),
        "statement_with_definitions_median": weighted_median(t.S_w_with_definitions.values.astype(float), ones),
        "D_median": weighted_median(log_length(t.W) - log_length(t.S_w), ones),
        "D_with_definitions_median": weighted_median(log_length(t.W) - log_length(t.S_w_with_definitions), ones),
    }
