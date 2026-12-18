"""Run one experiment and save its data (.npz) and figure (.pdf).

Examples
    python run_experiment.py bwm2
    python run_experiment.py bwm2 --graphon max
    python run_experiment.py bwm2 --sizes 100 200 300 400 --rate 0.1     # quick try
    python run_experiment.py edge-noise --graphon sincos64 --sizes 2000 2000 2000 2000
"""

import argparse
import os
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")

from graphon_sampling import plotting
from graphon_sampling.experiments import PRESETS, run, save_results, to_db
from graphon_sampling.graphons import GRAPHONS


def parse_arguments():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("preset", choices=list(PRESETS), help="experiment to start from")
    p.add_argument("--graphon", choices=list(GRAPHONS))
    p.add_argument("--sizes", type=int, nargs="+", help="numbers of nodes N")
    p.add_argument("--rate", type=float, dest="sampling_rate", help="sampling rate m/N")
    p.add_argument("--gap", type=float, dest="bandwidth_gap",
                   help="bandwidth = m - round(gap * m)")
    p.add_argument("--snr", type=float, dest="sample_snr_db", help="SNR of the samples, dB")
    p.add_argument("--edge-snr", type=float, nargs="+", dest="edge_snr_db",
                   help="SNR of the edge weights in dB, one value per graph")
    p.add_argument("--graphs", type=int, dest="num_graphs",
                   help="noisy graphs to average for each edge SNR")
    p.add_argument("--signals", type=int, dest="num_signals", help="signals to average")
    p.add_argument("--std", type=float, dest="coefficient_std",
                   help="standard deviation of the Fourier coefficients")
    p.add_argument("--base-size", type=int, help="nodes of the small graph of Algorithm 1")
    p.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    p.add_argument("--latex", action="store_true", help="typeset the figure with LaTeX")
    p.add_argument("--out", default="results", help="output folder (default: results)")
    return p.parse_args()


def main():
    args = vars(parse_arguments())
    preset, latex, out = args.pop("preset"), args.pop("latex"), args.pop("out")
    changes = {key: tuple(value) if isinstance(value, list) else value
               for key, value in args.items() if value is not None}
    experiment = replace(PRESETS[preset], **changes)

    print(experiment)
    errors = run(experiment)
    for name, values in errors.items():
        print(f"{name:>9} [dB]: " + "  ".join(f"{v:8.2f}" for v in to_db(values)))

    # The file name lists every setting that differs from the preset.
    tag = preset
    for key, value in changes.items():
        tag += f"_{key}=" + ("-".join(f"{v:g}" for v in value) if isinstance(value, tuple)
                             else str(value))
    path = os.path.join(out, tag)
    save_results(path + ".npz", experiment, errors)
    if latex:
        plotting.use_latex()
    plotting.plot_errors(experiment, errors).savefig(path + ".pdf", bbox_inches="tight")
    print(f"saved {path}.npz and .pdf")


if __name__ == "__main__":
    main()
