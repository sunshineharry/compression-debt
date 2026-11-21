"""The conferences of the computer-vision sample and the rule that fixes which commit of a paper's code is measured.

Paper: Supplementary Information, computer vision, "Sample". The measured commit is the last one up to 150 days after
the conference starts. For conferences before AI-assisted coding it must also not be later than the general
availability of GitHub Copilot, so that no code of the earlier group can have been written with it.
"""

from __future__ import annotations

import tomllib
from datetime import date, timedelta

from ctd.workdir import REPOSITORY_DATA

with open(REPOSITORY_DATA / "records" / "sources.toml", "rb") as _handle:
    _papers = tomllib.load(_handle)["computer_vision_papers"]
START = {c["name"]: date.fromisoformat(c["start"]) for c in _papers["conference"]}
BEFORE_AI_CODING = {c["name"] for c in _papers["conference"] if c["group"] == "before"}
CODE_WINDOW = timedelta(days=_papers["code_window_days"])
COPILOT_GENERAL_AVAILABILITY = date.fromisoformat(_papers["before_ai_coding_cutoff"])


def code_cutoff(conference: str) -> date:
    cutoff = START[conference] + CODE_WINDOW
    return min(cutoff, COPILOT_GENERAL_AVAILABILITY) if conference in BEFORE_AI_CODING else cutoff


def page_name(conference: str) -> str:
    """Name of the conference on openaccess.thecvf.com."""
    return conference.replace(" ", "")
