"""Entry point: measure the downloaded originals and write the hand-off tables to <work>/tables/."""

import argparse
import logging
from collections.abc import Callable
from pathlib import Path

from ctd.measure.lean import headers, libraries, pull_requests, revisions
from ctd.workdir import REPOSITORY_DATA, Workdir

STEPS: dict[str, Callable[[Workdir, argparse.Namespace], object]] = {
    "mathlib": lambda work, _: libraries.mathlib(work),
    "mathlib_history": lambda work, _: pull_requests.write(work),
    "mathlib_headers": lambda work, _: headers.mathlib(work),
    "mathlib_revisions": lambda work, _: revisions.mathlib(work),
    "openai_build": lambda work, args: libraries.build_openai(work, args.batches),
    "openai": lambda work, _: libraries.openai(work, libraries.openai_project(work) / ".lake" / "build"),
    "openai_revisions": lambda work, _: revisions.openai(work),
    "projects": lambda work, args: libraries.projects(work, args.repo),
    "project_versions": lambda work, _: libraries.project_versions(work),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the downloaded originals and write the hand-off tables.")
    parser.add_argument("--work", type=lambda s: Path(s).resolve(), default=REPOSITORY_DATA)
    parser.add_argument("--batches", type=int, nargs="+", help="openai_build: compile only these batches (to share the build)")
    parser.add_argument("--repo", action="append", help="measure only these census projects (repeatable)")
    parser.add_argument("steps", nargs="*", choices=list(STEPS), help="what to measure (default: everything)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for step in args.steps or STEPS:
        STEPS[step](Workdir(args.work), args)
