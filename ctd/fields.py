"""Field groups shared across samples and analyses.

Paper: Methods, "Displacement between AI and human main theorems" and "Calls by each group of authors".
"""

from __future__ import annotations

ANALYSIS = "Analysis and probability"
ALGEBRA = "Algebra and number theory"
COMBINATORICS = "Combinatorics and geometry"
LOGIC = "Logic and computability"
OTHER = "Other"


def _invert[K: (str, int)](groups: dict[str, tuple[K, ...]]) -> dict[K, str]:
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
            "CategoryTheory",
            "FieldTheory",
            "GroupTheory",
            "LinearAlgebra",
            "NumberTheory",
            "RepresentationTheory",
            "RingTheory",
            "Condensed",
        ),
        COMBINATORICS: ("Combinatorics", "Geometry", "Topology", "AlgebraicTopology", "Order"),
        LOGIC: ("Computability", "ModelTheory", "SetTheory", "Logic"),
    }
)

MSC_CLASS = _invert(
    {
        ANALYSIS: (26, 28, *range(30, 36), 37, *range(39, 48), 49, 58, 60, 62, 65, 80, 81, 82, 90, 91, 94),
        ALGEBRA: (8, *range(11, 21), 22),
        COMBINATORICS: (5, 6, 51, 52, 53, 54, 55, 57),
        LOGIC: (3, 68),
    }
)


def openai_group(area: str) -> str:
    return OPENAI_AREA.get(area, OTHER)


def mathlib_group(module: str) -> str:
    parts = module.split(".")
    return MATHLIB_DIRECTORY.get(parts[1], OTHER) if len(parts) > 1 else OTHER


def msc_group(msc: int) -> str:
    return MSC_CLASS.get(msc, OTHER)
