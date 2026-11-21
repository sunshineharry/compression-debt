"""Field groups.

Paper: Methods, "Shape displacement" (strata by field group) and "Callers"
(strata by field group and quarter of entry).

Results are compared within four field groups. Each sample reaches a group from
its own label: an OpenAI main result from the area its release assigns to it,
a Mathlib theorem from its top-level Mathlib directory, and a human project
from the top-level MSC 2020 class of its main result. Anything without a group
is ``OTHER``; only Mathlib has such results (Data, Tactic, Control, ...).
"""

from __future__ import annotations

ANALYSIS = "Analysis and probability"
ALGEBRA = "Algebra and number theory"
COMBINATORICS = "Combinatorics and geometry"
LOGIC = "Logic and computability"
OTHER = "Other"
GROUPS = (ANALYSIS, ALGEBRA, COMBINATORICS, LOGIC)
# Fixed numbering of the fields (Algebra, Other, Analysis, Combinatorics, Logic). The random streams of the null models
# visit fields and blocks in this order, so the numbers of a null model depend on it.
FIELD_ORDER = (ALGEBRA, OTHER, ANALYSIS, COMBINATORICS, LOGIC)


def _invert(groups: dict[str, tuple]) -> dict:
    return {label: group for group, labels in groups.items() for label in labels}


OPENAI_AREA = _invert(
    {
        ANALYSIS: ("Analysis", "MeasureTheory", "Probability", "MathematicalPhysics", "InformationTheory"),
        ALGEBRA: (
            "Algebra",
            "AlgebraicGeometry",
            "CategoryTheory",
            "GroupTheory",
            "LinearAlgebra",
            "NumberTheory",
            "RepresentationTheory",
            "RingTheory",
        ),
        COMBINATORICS: ("Combinatorics", "Geometry", "Topology"),
        LOGIC: ("Computability", "ModelTheory", "SetTheory"),
    }
)

MATHLIB_DIRECTORY = _invert(
    {
        ANALYSIS: ("Analysis", "MeasureTheory", "Probability", "Dynamics", "InformationTheory"),
        ALGEBRA: (
            "Algebra",
            "AlgebraicGeometry",
            "AlgebraicTopology",
            "CategoryTheory",
            "FieldTheory",
            "GroupTheory",
            "LinearAlgebra",
            "NumberTheory",
            "RepresentationTheory",
            "RingTheory",
            "Condensed",
        ),
        COMBINATORICS: ("Combinatorics", "Geometry", "Topology", "Order"),
        LOGIC: ("Computability", "ModelTheory", "SetTheory", "Logic"),
    }
)

MSC_CLASS = _invert(
    {
        ANALYSIS: (
            26,
            28,
            30,
            31,
            32,
            33,
            34,
            35,
            37,
            39,
            40,
            41,
            42,
            43,
            44,
            45,
            46,
            47,
            49,
            58,
            60,
            62,
            65,
            80,
            81,
            82,
            90,
            91,
            94,
        ),
        ALGEBRA: (6, 8, *range(11, 21), 22),
        COMBINATORICS: (5, 51, 52, 53, 54, 55, 57),
        LOGIC: (3, 68),
    }
)


def openai_group(area: str) -> str:
    return OPENAI_AREA.get(area, OTHER)


def mathlib_group(module: str) -> str:
    """Group of a Mathlib module ``Mathlib.<Directory>...`` from its top-level directory."""
    parts = module.split(".")
    return MATHLIB_DIRECTORY.get(parts[1], OTHER) if len(parts) > 1 else OTHER


def msc_group(msc: int) -> str:
    return MSC_CLASS.get(msc, OTHER)
