"""Plot saved results.

Examples
    python plot_results.py results/FILE.npz              # all methods in one figure
    python plot_results.py results/FILE.npz --split      # Fig. A: Anis vs Gphon-Alg
                                                         # Fig. B: Gphon-Alg vs random
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")

from graphon_sampling import plotting
from graphon_sampling.experiments import METHODS, load_results


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--split", action="store_true", help="two figures instead of one")
    p.add_argument("--latex", action="store_true", help="typeset with LaTeX")
    args = p.parse_args()

    if args.latex:
        plotting.use_latex()
    experiment, errors = load_results(args.file)
    figures = {"": METHODS}
    if args.split:
        figures = {"_A": ("anis", "transfer"), "_B": ("transfer", "random")}
    stem = os.path.splitext(args.file)[0]
    for suffix, methods in figures.items():
        figure = plotting.plot_errors(experiment, errors, methods)
        figure.savefig(stem + suffix + ".pdf", bbox_inches="tight")
        print("saved", stem + suffix + ".pdf")


if __name__ == "__main__":
    main()
