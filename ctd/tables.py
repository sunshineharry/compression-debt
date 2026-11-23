"""Hand-off tables between measurement (stage one) and analysis (stage two).

Paper: Methods, "Samples of AI and human main theorems" and "Written and unfolded lengths". Stage one writes these tables under
``<work>/tables/``; stage two reads only them. A column is
named after the paper's notation wherever the paper has one (``S_w`` is
|S|_w, ``P_u`` is |P|_u, ...). Lengths are integer token counts; names are Lean
full names.

``library`` takes the values ``mathlib``, ``openai`` and ``<owner>/<repo>`` for a
human project.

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

PROJECTS = Table(
    "projects",
    "one census project at the version that is measured",
    (
        Column("library", _STR, "the project's repository, owner/repo"),
        Column("commit", _STR, "measured commit (full hash)"),
        Column("toolchain", _STR, "the Lean toolchain the project pins at that commit (its lean-toolchain file)"),
        Column("version_date", _STR, "commit date of the measured commit, YYYY-MM-DD"),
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
    ),
)

DECLARATION_HEADERS = Table(
    "declaration_headers",
    "how one declaration of Mathlib or of the OpenAI release is introduced in its source",
    (
        Column("library", _STR, "mathlib or openai"),
        Column("name", _STR, "full name"),
        Column("keyword", _STR, "the declaration's keyword: theorem, lemma, instance, def, ... (empty when none is found)"),
        Column("simp", _BOOL, "the attribute block right before the keyword carries simp (a simplification lemma)"),
        Column("statement_names", _INT, "names written in the statement, each occurrence counted"),
    ),
)

_HASHES = pa.list_(pa.field("element", _STR))

MATHLIB_BLAME = Table(
    "mathlib_blame",
    "the commits that last changed the lines of one Mathlib declaration at the measured commit (git blame)",
    (
        Column("name", _STR, "full name"),
        Column("name_commit", _STR, "commit that last changed the line with the declaration's name (full hash)", nullable=True),
        Column("line_commits", _HASHES, "commits that last changed the lines from the name to the end of the declaration"),
    ),
)

MATHLIB_REVISIONS = Table(
    "mathlib_revisions",
    "one Mathlib theorem read from the source of Mathlib at one moment after it entered",
    (
        Column("name", _STR, "full name"),
        Column("moment", _STR, "entry, 23, 182, 365 or 730 (days after entry), measured"),
        Column(
            "commit",
            _STR,
            "commit read: the introducing commit, the last first-parent commit before the moment, the measured commit",
        ),
        Column("time", _TIME, "commit time of the commit read"),
        Column("path", _STR, "file in which the theorem was found", nullable=True),
        Column("S_w", _INT, "|S|_w, written length of the statement", nullable=True),
        Column("P_b", _INT, "|P|_b, written length of the bare proof", nullable=True),
    ),
)

OPENAI_REVISIONS = Table(
    "openai_revisions",
    "one theorem or lemma of the measured OpenAI release, read in the commit that added it and at the latest commit",
    (
        Column("path", _STR, "file of the release"),
        Column("name", _STR, "name as written"),
        Column("occurrence", _INT, "how many theorems of the same written name come before it in the file"),
        Column("added_commit", _STR, "first commit whose file holds the theorem (full hash)"),
        Column("added_time", _TIME, "commit time of that commit"),
        Column("S_w_added", _INT, "|S|_w in that commit"),
        Column("P_b_added", _INT, "|P|_b in that commit"),
        Column("S_w_latest", _INT, "|S|_w at the latest commit (sources.toml)", nullable=True),
        Column("P_b_latest", _INT, "|P|_b at the latest commit; null when the theorem is not found there", nullable=True),
        Column("latest_time", _TIME, "commit time of the latest commit"),
    ),
)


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
