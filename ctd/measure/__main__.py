"""Entry point: measure the downloaded originals and write the hand-off tables to <work>/tables/."""

import argparse
import logging
from pathlib import Path

from ctd.measure.lean import libraries, pull_requests
from ctd.workdir import REPOSITORY_DATA, Workdir

STEPS = ("mathlib", "mathlib_history", "openai", "projects", "computer_vision")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the downloaded originals and write the hand-off tables.")
    parser.add_argument("--work", type=lambda s: Path(s).resolve(), default=REPOSITORY_DATA)
    parser.add_argument("--build", type=Path, help="compiled OpenAI release (directory with lib/lean) instead of compiling it")
    parser.add_argument("--index", type=Path, help="compiled projects (one folder per project) instead of compiling them")
    parser.add_argument("--repo", action="append", help="measure only these census projects (repeatable)")
    parser.add_argument(
        "--reuse-export", action="store_true", help="use the constants already exported instead of exporting again"
    )
    parser.add_argument("steps", nargs="*", choices=STEPS, help="what to measure (default: everything)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    work = Workdir(args.work)
    for step in args.steps or STEPS:
        if step == "mathlib":
            libraries.mathlib(work, args.reuse_export)
        elif step == "mathlib_history":
            pull_requests.write(work)
        elif step == "openai":
            if args.build is None:
                raise SystemExit("ERROR the OpenAI release is not compiled by this command yet: pass --build <compiled release>")
            libraries.openai(work, args.build, args.reuse_export)
        elif step == "computer_vision":
            from ctd.measure import pytorch  # noqa: PLC0415  (written by the computer-vision branch)

            pytorch.measure(work)
        else:
            libraries.projects(work, args.index, args.repo)
