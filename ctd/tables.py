"""Hand-off Parquet tables between measurement (stage one) and analysis (stage two)."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass(frozen=True)
class Column:
    name: str
    dtype: pa.DataType
    doc: str
    nullable: bool = False


@dataclass(frozen=True)
class Table:
    name: str
    doc: str
    columns: tuple[Column, ...]

    @property
    def schema(self) -> pa.Schema:
        return pa.schema([pa.field(c.name, c.dtype, nullable=c.nullable) for c in self.columns])

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


_STR, _INT, _BOOL = pa.string(), pa.int64(), pa.bool_()
_TIME = pa.timestamp("ms", tz="UTC")
_HASHES = pa.list_(pa.field("element", _STR))
THEOREM_KIND = "thm"
DEFINITION_KINDS = ("def", "opaque", "induct", "ctor", "quot", "axiom", "rec")

RESULTS = Table(
    "results",
    "one non-helper declaration together with same-file single-caller helper theorems merged into it",
    (
        Column("library", _STR, "mathlib, openai, or owner/repo"),
        Column("name", _STR, "full name"),
        Column("module", _STR, "declaring module"),
        Column("kind", _STR, "kernel kind: thm, def, induct, ..."),
        Column("field", _STR, "field group", nullable=True),
        Column("S_w", _INT, "|S|_w, written statement length"),
        Column("P_w_own", _INT, "written proof length with same-file single-caller helpers merged in"),
        Column("S_u", _INT, "|S|_u, unfolded statement length"),
        Column("P_u", _INT, "|P|_u, unfolded proof length"),
        Column("P_marg", _INT, "marginal unfolded proof length: proof cone minus statement cone"),
        Column("sorry", _BOOL, "declaration or dependency cone uses sorry", nullable=True),
        Column("n_helpers", _INT, "merged same-file single-caller helper count"),
        Column("kernel_fallback", _BOOL, "no written names; references taken from kernel term"),
        Column("main", _BOOL, "main theorem of its library"),
    ),
)

DECLARATIONS = Table(
    "declarations",
    "one declaration with helpers unmerged",
    (
        Column("library", _STR, "library"),
        Column("name", _STR, "full name"),
        Column("module", _STR, "declaring module"),
        Column("kind", _STR, "kernel kind: thm, def, induct, ..."),
        Column("s_tok", _INT, "|S_i|_w, written statement length"),
        Column("p_tok", _INT, "|P_i|_b, written bare proof or body length"),
        Column("start_line", _INT, "0-based start line", nullable=True),
    ),
)

WRITTEN_NAMES = Table(
    "written_names",
    "declaration-level and module-level constant references",
    (
        Column("library", _STR, "caller library"),
        Column("caller", _STR, "calling declaration; null for module-level external rows", nullable=True),
        Column("callee", _STR, "referenced constant"),
        Column("part", _STR, "S (statement) or P (proof); null for module-level rows", nullable=True),
        Column("module", _STR, "caller module", nullable=True),
        Column("exact", _BOOL, "written as callee's own name rather than resolved prefix"),
        Column("written", _BOOL, "primary source-written edge"),
    ),
)

MODULE_IMPORTS = Table(
    "module_imports",
    "direct module imports",
    (
        Column("library", _STR, "library"),
        Column("module", _STR, "importing module"),
        Column("imported", _STR, "imported module"),
    ),
)

PROJECTS = Table(
    "projects",
    "measured human census project metadata",
    (
        Column("library", _STR, "owner/repo"),
        Column("commit", _STR, "measured commit"),
        Column("toolchain", _STR, "pinned Lean toolchain"),
        Column("version_date", _STR, "commit date YYYY-MM-DD"),
    ),
)

MATHLIB_ENTRIES = Table(
    "mathlib_entries",
    "Mathlib declaration introducing commit",
    (
        Column("name", _STR, "full name"),
        Column("path", _STR, "source file at measured commit"),
        Column("commit", _STR, "introducing commit"),
        Column("time", _TIME, "introducing commit time"),
        Column("pr", _INT, "pull request number", nullable=True),
        Column("commit_type", _STR, "conventional commit type"),
        Column("author_ids", pa.list_(pa.field("element", _INT)), "anonymous author ids"),
        Column("ai_assisted", _BOOL, "carries AI-assistance label"),
    ),
)

MATHLIB_PRS = Table(
    "mathlib_prs",
    "Mathlib pull request snapshot",
    (
        Column("number", _INT, "pull request number"),
        Column("created", _TIME, "creation time"),
        Column("merged", _TIME, "merge time", nullable=True),
        Column("closed", _TIME, "closing time", nullable=True),
        Column("ai_label", _BOOL, "carries AI-assistance label"),
        Column("bot", _BOOL, "opened by bot"),
    ),
)

DECLARATION_HEADERS = Table(
    "declaration_headers",
    "Mathlib declaration source keyword and simp attribute",
    (
        Column("name", _STR, "full name"),
        Column("keyword", _STR, "declaration keyword"),
        Column("simp", _BOOL, "carries simp attribute"),
        Column("statement_names", _INT, "names written in statement"),
    ),
)

MATHLIB_BLAME = Table(
    "mathlib_blame",
    "git blame commits of Mathlib declaration lines",
    (
        Column("name", _STR, "full name"),
        Column("name_commit", _STR, "commit of name line", nullable=True),
        Column("line_commits", _HASHES, "commits of declaration lines"),
    ),
)

MATHLIB_REVISIONS = Table(
    "mathlib_revisions",
    "Mathlib theorem source lengths across history",
    (
        Column("name", _STR, "full name"),
        Column("moment", _STR, "entry, 23, 182, 365, 730, or measured"),
        Column("commit", _STR, "commit read"),
        Column("time", _TIME, "commit time"),
        Column("path", _STR, "file path", nullable=True),
        Column("S_w", _INT, "|S|_w", nullable=True),
        Column("P_b", _INT, "|P|_b", nullable=True),
    ),
)

OPENAI_REVISIONS = Table(
    "openai_revisions",
    "OpenAI theorem source lengths at addition and latest commit",
    (
        Column("path", _STR, "file path"),
        Column("name", _STR, "written name"),
        Column("occurrence", _INT, "0-based occurrence in file"),
        Column("added_commit", _STR, "introducing commit"),
        Column("added_time", _TIME, "introducing commit time"),
        Column("S_w_added", _INT, "|S|_w at addition"),
        Column("P_b_added", _INT, "|P|_b at addition"),
        Column("S_w_latest", _INT, "|S|_w at latest", nullable=True),
        Column("P_b_latest", _INT, "|P|_b at latest", nullable=True),
        Column("latest_time", _TIME, "latest commit time"),
    ),
)


def rows(frame: pd.DataFrame, mask: Any) -> pd.DataFrame:
    """Narrow ``frame.loc[mask]`` to ``DataFrame`` for static type checking."""
    return frame.loc[mask]


def not_sorry(frame: pd.DataFrame) -> np.ndarray:
    return ~frame["sorry"].fillna(False).to_numpy(dtype=bool)


def path(table: Table, root: Path) -> Path:
    return Path(root) / f"{table.name}.parquet"


def to_arrow(table: Table, frame: pd.DataFrame) -> pa.Table:
    missing = [c for c in table.column_names if c not in frame.columns]
    extra = [c for c in frame.columns if c not in table.column_names]
    if missing or extra:
        raise ValueError(f"{table.name}: missing {missing}, unexpected {extra}")
    out = pa.Table.from_pandas(frame[table.column_names], schema=table.schema, preserve_index=False, safe=True)
    for c in table.columns:
        if not c.nullable and out.column(c.name).null_count:
            raise ValueError(f"{table.name}.{c.name}: unexpected nulls")
    return out


def write(table: Table, frame: pd.DataFrame, root: Path) -> Path:
    target = path(table, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrow_table = to_arrow(table, frame)
    tmp = target.with_name(f".{table.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(arrow_table, tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def read(
    table: Table,
    root: Path,
    columns: list[str] | None = None,
    filters: list[tuple[Any, ...]] | None = None,
) -> pd.DataFrame:
    source = path(table, root)
    found = pq.read_schema(source)
    if not found.remove_metadata().equals(table.schema):
        raise ValueError(f"{source}: schema mismatch on {table.name}")
    unknown = [c for c in columns or [] if c not in table.column_names]
    if unknown:
        raise KeyError(f"{table.name} has no columns {unknown}")
    return pq.read_table(source, columns=columns, filters=filters).to_pandas()


def replace_library(table: Table, frame: pd.DataFrame, root: Path, *, drop: Iterable[str] = ()) -> Path:
    target = path(table, root)
    replaced = list(set(frame["library"]) | set(drop))
    if target.exists():
        if not replaced:
            return target
        old = read(table, root)
        frame = pd.concat([rows(old, ~old["library"].isin(replaced)), frame], ignore_index=True)
    return write(table, frame, root)
