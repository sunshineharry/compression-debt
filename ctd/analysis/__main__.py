"""Entry point: compute every number, table and result of the paper from <work>/tables/ into <work>/results/."""

import argparse
import logging
from pathlib import Path

from ctd import statistics
from ctd.analysis import results
from ctd.workdir import REPOSITORY_DATA, Workdir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse the hand-off tables.")
    parser.add_argument("--work", type=lambda s: Path(s).resolve(), default=REPOSITORY_DATA)
    parser.add_argument("--graphs", type=int, default=statistics.GRAPHS, help="random graphs per null model (0 skips them)")
    args = parser.parse_args()
    if args.graphs < 0:
        parser.error("--graphs must be 0 or more")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    results.run(Workdir(args.work), args.graphs)
