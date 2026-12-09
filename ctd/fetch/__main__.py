"""Entry point: download the originals that the records name into <work>/downloads/."""

import argparse
import logging
import subprocess
from pathlib import Path

from ctd.fetch import lean
from ctd.workdir import REPOSITORY_DATA, Workdir

STEPS = ("projects", "toolchains", "mathlib", "openai")  # projects first: ``toolchains --repo`` reads their checkouts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the originals that the records name.")
    parser.add_argument("--work", type=lambda s: Path(s).resolve(), default=REPOSITORY_DATA)
    parser.add_argument("--repo", action="append", help="download only these census projects (repeatable)")
    parser.add_argument("--toolchain", action="append", help="download only these Lean toolchains (repeatable)")
    parser.add_argument("steps", nargs="*", choices=STEPS, help="what to download (default: everything)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    work, failed = Workdir(args.work), []
    for step in args.steps or STEPS:
        try:
            if step == "projects":
                lean.projects(work, args.repo)
            elif step == "toolchains":
                lean.toolchains(work, args.repo, args.toolchain)
            elif step == "mathlib":
                lean.mathlib(work)
            else:
                lean.openai(work)
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:  # the other steps still run
            logging.error("%s: %s", step, error)
            failed.append(step)
    if failed:
        raise SystemExit(f"{len(failed)} steps failed: {failed}")
