"""Entry point: download the originals named in data/records/sources/sources.toml into <work>/downloads/."""

import argparse
import logging
from pathlib import Path

from ctd.fetch import lean
from ctd.workdir import REPOSITORY_DATA, Workdir

STEPS = {
    "mathlib": lean.mathlib,
    "openai": lean.openai,
    "projects": lean.projects,
    "toolchains": lean.toolchains,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the originals named in sources.toml.")
    parser.add_argument("--work", type=lambda s: Path(s).resolve(), default=REPOSITORY_DATA)
    parser.add_argument("--repo", action="append", help="download only these census projects (repeatable)")
    parser.add_argument("--toolchain", action="append", help="download only these Lean toolchains (repeatable)")
    parser.add_argument("steps", nargs="*", choices=list(STEPS), help="what to download (default: everything)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for step in args.steps or list(STEPS):
        if step == "projects":
            lean.projects(Workdir(args.work), args.repo)
        elif step == "toolchains":
            lean.toolchains(Workdir(args.work), args.repo, args.toolchain)
        else:
            STEPS[step](Workdir(args.work))
