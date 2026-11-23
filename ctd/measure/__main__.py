"""Entry point: measure the downloaded originals and write the hand-off tables to <work>/tables/."""

import argparse
import logging
import shutil
from pathlib import Path

from ctd.measure.lean import headers, libraries, pull_requests, revisions
from ctd.workdir import REPOSITORY_DATA, Workdir

STEPS = (
    "mathlib",
    "mathlib_history",
    "mathlib_headers",
    "mathlib_revisions",
    "openai_build",
    "openai",
    "openai_headers",
    "openai_revisions",
    "projects",
    "project_versions",
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the downloaded originals and write the hand-off tables.")
    parser.add_argument("--work", type=lambda s: Path(s).resolve(), default=REPOSITORY_DATA)
    parser.add_argument(
        "--batches", type=int, nargs="+", help="openai_build: compile only these batches (to share the build out)"
    )
    parser.add_argument("--repo", action="append", help="measure only these census projects (repeatable)")
    parser.add_argument("steps", nargs="*", choices=STEPS, help="what to measure (default: everything)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    work = Workdir(args.work)
    recorded = work.recorded()
    mathlib_checkout = work.downloads / "lean" / "mathlib" / "mathlib4"
    release = work.downloads / "lean" / "openai" / "math"
    for step in args.steps or STEPS:
        if step == "mathlib":
            libraries.mathlib(work)
        elif step == "mathlib_history":
            pull_requests.write(work)
        elif step == "mathlib_headers":
            headers.mathlib(work, libraries.library_directory(mathlib_checkout), mathlib_checkout, recorded["mathlib"]["commit"])
        elif step == "mathlib_revisions":
            revisions.mathlib(work, mathlib_checkout, recorded["mathlib"]["commit"])
        elif step == "openai_build":
            libraries.build_openai(work, args.batches)
        elif step == "openai":
            libraries.openai(work, libraries.openai_project(work) / ".lake" / "build")
        elif step == "openai_headers":
            sources = libraries.openai_sources(work)
            try:
                headers.openai(work, libraries.openai_project(work) / ".lake" / "build" / "lib" / "lean", sources / "lean")
            finally:
                shutil.rmtree(sources, ignore_errors=True)
        elif step == "openai_revisions":
            revisions.openai(work, release, recorded["openai"]["commit"], recorded["openai"]["latest"])
        elif step == "project_versions":
            libraries.project_versions(work)
        else:
            libraries.projects(work, args.repo)
