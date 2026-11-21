"""Entry point: compute every number, table and result of the paper from <work>/tables/ into <work>/results/."""

import argparse
import logging
from pathlib import Path

from ctd.analysis import results
from ctd.analysis.use import null_order
from ctd.workdir import REPOSITORY_DATA, Workdir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse the hand-off tables.")
    parser.add_argument("--work", type=lambda s: Path(s).resolve(), default=REPOSITORY_DATA)
    parser.add_argument(
        "--graphs",
        type=int,
        default=null_order.GRAPHS,
        help="random graphs per null model (default: the paper's 1,000; 0 skips the null models)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    results.run(Workdir(args.work), args.graphs)
