"""Hand-off tables between measurement (stage one) and analysis (stage two).

Paper: Methods, "Data" and "Lengths". Stage one writes these tables under
``<work>/tables/``; stage two reads only them. A column is
named after the paper's notation wherever the paper has one (``S_w`` is
|S|_w, ``P_u`` is |P|_u, ...). Lengths are integer token counts; names are Lean
full names (or Python qualified names for the computer-vision libraries).

``library`` takes the values ``mathlib``, ``openai``, ``<owner>/<repo>`` for a
human project, and ``cv:<owner>/<repo>`` for a computer-vision repository.

Each table is a parquet file with a fixed Arrow schema. ``write`` refuses a frame
whose columns or types do not match; ``read`` refuses a file that does not match.
The schema is therefore the single definition of every column name below; no
other module spells out the column lists.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass(frozen=True)
class Column:
    name: str
    type: pa.DataType
    meaning: str
    nullable: bool = False


@dataclass(frozen=True)
class Table:
    name: str
    row: str
    columns: tuple[Column, ...]

    @property
    def schema(self) -> pa.Schema:
        return pa.schema([pa.field(c.name, c.type, nullable=c.nullable) for c in self.columns])

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


_STR, _INT, _BOOL = pa.string(), pa.int64(), pa.bool_()
_TIME = pa.timestamp("ms", tz="UTC")  # parquet stores milliseconds

RESULTS = Table(
    "results",
    "one result: a declaration together with the helper declarations written only for it",
    (
        Column("library", _STR, "library the result belongs to"),
        Column("name", _STR, "full name of the result"),
        Column("module", _STR, "module that declares it"),
        Column("kind", _STR, "kernel kind: thm, def, induct, ..."),
        Column("field", _STR, "field group of the result (Methods, Shape displacement)", nullable=True),
        Column("S_w", _INT, "|S|_w, written length of the statement"),
        Column("P_w_own", _INT, "written length of the proof with the result's own helpers merged in"),
        Column("S_u", _INT, "|S|_u, unfolded length of the statement"),
        Column("P_u", _INT, "|P|_u, unfolded length of the proof"),
        Column("P_marg", _INT, "marginal unfolded proof length: the proof cone minus the statement cone"),
        Column("sorry", _BOOL, "the result or its dependency cone uses sorry", nullable=True),
        Column("n_helpers", _INT, "number of helper declarations merged into the result"),
        Column("kernel_fallback", _BOOL, "no written names; references were taken from the kernel term"),
        Column("main", _BOOL, "a main result of its library as defined in Methods, Data"),
    ),
)

DECLARATIONS = Table(
    "declarations",
    "one declaration, helpers not merged",
    (
        Column("library", _STR, "library the declaration belongs to"),
        Column("name", _STR, "full name"),
        Column("module", _STR, "module that declares it"),
        Column("s_tok", _INT, "|S_i|_w, written length of the statement"),
        Column("p_tok", _INT, "|P_i|_w, written length of the proof or body"),
        Column("start_line", _INT, "0-based source line where the declaration starts", nullable=True),
    ),
)

WRITTEN_NAMES = Table(
    "written_names",
    "one name written in the source of a module (each caller, callee, part once)",
    (
        Column("library", _STR, "library of the caller"),
        Column(
            "caller",
            _STR,
            "declaration whose source writes the name; null when only the module is recorded",
            nullable=True,
        ),
        Column("callee", _STR, "the constant named, as recorded in the .ilean reference table"),
        Column("part", _STR, "S if written in the statement, P if in the proof; null when not recorded", nullable=True),
        Column("module", _STR, "module of the caller", nullable=True),
        Column("exact", _BOOL, "the name is written as the callee's own name, not resolved to a prefix of it"),
        Column("written", _BOOL, "the name is written in the source, not only present in the kernel term of the statement"),
    ),
)

MODULE_IMPORTS = Table(
    "module_imports",
    "one import line of a module",
    (
        Column("library", _STR, "library of the importing module"),
        Column("module", _STR, "importing module"),
        Column("imported", _STR, "imported module"),
    ),
)

MATHLIB_ENTRIES = Table(
    "mathlib_entries",
    "one Mathlib declaration and the commit that introduced it",
    (
        Column("name", _STR, "full name"),
        Column("path", _STR, "source file at the measured commit"),
        Column("commit", _STR, "introducing commit (full hash)"),
        Column("time", _TIME, "commit time of the introducing commit"),
        Column("pr", _INT, "pull request merged by the introducing commit", nullable=True),
        Column("commit_type", _STR, "conventional-commit type of the introducing commit (feat, chore, ...)"),
        Column(
            "author_ids",
            pa.list_(pa.field("element", _INT)),
            "authors of the introducing commit as anonymous integer ids",
        ),
        Column("ai_assisted", _BOOL, "the pull request carries an AI-assistance label"),
    ),
)

MATHLIB_PRS = Table(
    "mathlib_prs",
    "one Mathlib pull request",
    (
        Column("number", _INT, "pull request number"),
        Column("created", _TIME, "creation time"),
        Column("merged", _TIME, "merge time", nullable=True),
        Column("closed", _TIME, "closing time", nullable=True),
        Column("ai_label", _BOOL, "carries an AI-assistance label"),
        Column("bot", _BOOL, "opened by a bot account"),
        Column("first_review", _TIME, "time of the first review by someone other than the author", nullable=True),
    ),
)

PULL_REQUEST_RESULTS = Table(
    "pull_request_results",
    "the results that one merged pull request introduced into Mathlib in 2024-02 to 2026-09 (feat or fix commits)",
    (
        Column("number", _INT, "pull request number"),
        Column("results", _INT, "number of results that the pull request introduced"),
    ),
)

CV_MODELS = Table(
    "cv_models",
    "one computer-vision paper whose code has a main model",
    (
        Column("conference", _STR, "CVPR or ICCV"),
        Column("year", _INT, "year of the conference"),
        Column("repository", _STR, "GitHub repository of the paper's code, owner/repo"),
        Column("commit", _STR, "measured commit (full hash)"),
        Column("model", _STR, "class name of the main model"),
        Column("S_w", _INT, "|S|_w of the main model: written length of its constructor"),
        Column("S_u", _INT, "|S|_u: unfolded length of its constructor"),
        Column("P_w", _INT, "|P|w: written length of its forward pass with its own modules"),
        Column("P_u", _INT, "|P|_u: unfolded length of its forward pass"),
    ),
)

TABLES: dict[str, Table] = {
    t.name: t
    for t in (
        RESULTS,
        DECLARATIONS,
        WRITTEN_NAMES,
        MODULE_IMPORTS,
        MATHLIB_ENTRIES,
        MATHLIB_PRS,
        PULL_REQUEST_RESULTS,
        CV_MODELS,
    )
}


def path(table: Table, root: Path) -> Path:
    return Path(root) / f"{table.name}.parquet"


def to_arrow(table: Table, frame: pd.DataFrame) -> pa.Table:
    """Convert a frame to the table's Arrow schema; raise if a column is missing, extra or of the wrong type."""
    missing = [c for c in table.column_names if c not in frame.columns]
    extra = [c for c in frame.columns if c not in table.column_names]
    if missing or extra:
        raise ValueError(f"{table.name}: missing columns {missing}, unexpected columns {extra}")
    out = pa.Table.from_pandas(frame[table.column_names], schema=table.schema, preserve_index=False, safe=True)
    for c in table.columns:
        if not c.nullable and out.column(c.name).null_count:
            raise ValueError(f"{table.name}.{c.name}: {out.column(c.name).null_count} nulls in a non-nullable column")
    return out


def write(table: Table, frame: pd.DataFrame, root: Path) -> Path:
    target = path(table, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(to_arrow(table, frame), target)
    return target


def read(table: Table, root: Path, columns: list[str] | None = None, filters: list[tuple] | None = None) -> pd.DataFrame:
    """Read a table, checking that the file carries the table's schema."""
    source = path(table, root)
    found = pq.read_schema(source)
    if not found.remove_metadata().equals(table.schema):
        raise ValueError(f"{source}: schema differs from table {table.name}:\n{found}\nexpected\n{table.schema}")
    unknown = [c for c in columns or [] if c not in table.column_names]
    if unknown:
        raise KeyError(f"{table.name} has no columns {unknown}")
    return pq.read_table(source, columns=columns, filters=filters).to_pandas()


def replace_library(table: Table, frame: pd.DataFrame, root: Path) -> Path:
    """Write the rows of one library into a table that may already hold other libraries (rows of that library are replaced)."""
    target = path(table, root)
    if target.exists():
        old = read(table, root)
        frame = pd.DataFrame(pd.concat([old[~old.library.isin(set(frame.library))], frame], ignore_index=True))
    return write(table, frame, root)
