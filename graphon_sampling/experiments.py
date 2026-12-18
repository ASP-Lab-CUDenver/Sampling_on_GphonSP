"""Experiment settings, the main loop, and reading/writing results.

One experiment is a sequence of graphs of the same graphon. For every graph:
build the adjacency matrix, choose the nodes with each method, then average the
reconstruction error over random bandlimited signals with noisy samples.
"""

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np

from .graphons import GRAPHONS
from .graphs import adjacency_from_graphon, laplacian
from .sampling import anis_sampling_set, random_sampling_set, transfer_sampling_set
from .signals import Reconstructor, awgn, random_signal

METHODS = ("anis", "transfer", "random")


@dataclass(frozen=True)
class Experiment:
    """All parameters of one experiment.

    A graph with N nodes is sampled at m = round(sampling_rate * N) nodes, and the
    signals have bandwidth k = m - round(bandwidth_gap * m).
    """

    graphon: str = "sum"                    # key in graphons.GRAPHONS
    sizes: Tuple[int, ...] = (500, 1000, 1500, 2000)
    sampling_rate: float = 0.05             # m / N
    bandwidth_gap: float = 0.1              # 0: BWM1, 0.10: BWM2 and BWM4, 0.15: BWM3
    exponential_tail: bool = False          # True: BWM4
    sample_snr_db: float = 20               # noise on the samples
    edge_snr_db: Optional[Tuple[float, ...]] = None  # noise on the edges, one per graph
    num_graphs: int = 1                     # noisy graphs averaged per edge SNR
    num_signals: int = 50                   # signals averaged per graph
    coefficient_std: float = 0.5            # standard deviation of the Fourier coefficients
    run_anis: bool = True                   # False: run it on the small graph only
    base_size: Optional[int] = None         # nodes of the small graph; None: see ``base``
    seed: Optional[int] = None

    def __post_init__(self):
        if self.graphon not in GRAPHONS:
            raise ValueError(f"unknown graphon {self.graphon!r}; choose from {list(GRAPHONS)}")
        if self.edge_snr_db is not None and len(self.edge_snr_db) != len(self.sizes):
            raise ValueError("edge_snr_db needs one value per entry of sizes")
        if self.num_graphs > 1 and self.edge_snr_db is None:
            raise ValueError("num_graphs > 1 needs edge noise; otherwise all graphs are equal")
        wrong = [n for n in self.sizes if n % self.base]
        if wrong:
            raise ValueError(f"sizes {wrong} are not multiples of the small graph's {self.base}")

    @property
    def base(self):
        """Nodes of the small graph whose sampling set Algorithm 1 reuses.

        By default the first graph of the sequence; in the experiment with noisy
        edges, a noise-free graph with half as many nodes.
        """
        if self.base_size is not None:
            return self.base_size
        return self.sizes[0] if self.edge_snr_db is None else self.sizes[0] // 2


PRESETS = {
    "bwm1": Experiment(bandwidth_gap=0),
    "bwm2": Experiment(),
    "bwm3": Experiment(bandwidth_gap=0.15),
    "bwm4": Experiment(exponential_tail=True),
    "large": Experiment(sizes=(3000, 6000, 9000, 12000), run_anis=False),
    "edge-noise": Experiment(graphon="sin100", sizes=(1000,) * 4, edge_snr_db=(10, 15, 20, 25),
                             num_graphs=10),
}


def run(experiment, log=print):
    """Run an experiment.

    Returns a dict with one array per method (keys "anis", "transfer", "random")
    holding the mean reconstruction error for each entry of ``sizes``,
        ||x_rec - x||_2 / sqrt(N),   with ||x||_2 = 1.
    The mean is taken over the signals and, with noisy edges, also over
    ``num_graphs`` independent realizations of the noise.
    """
    e = experiment
    graphon = GRAPHONS[e.graphon]
    rng = np.random.RandomState(e.seed)
    py_rng = random.Random(e.seed)
    methods = METHODS if e.run_anis else ("transfer", "random")
    errors = {name: np.zeros(len(e.sizes)) for name in methods}

    # Sampling set of the small graph, reused by Algorithm 1 on all the others.
    base_set = anis_sampling_set(adjacency_from_graphon(graphon, e.base),
                                 round(e.sampling_rate * e.base))

    for i, n in enumerate(e.sizes):
        start = time.time()
        edge_snr = None if e.edge_snr_db is None else e.edge_snr_db[i]
        for _ in range(e.num_graphs):
            A = adjacency_from_graphon(graphon, n, edge_snr, rng)
            for name, total in _summed_errors(e, A, base_set, edge_snr, rng, py_rng).items():
                errors[name][i] += total

        # Average over the graphs and signals, for the current entry i only.
        # Note: an earlier version of this code divided the whole vector here, so
        # the entries of previous graphs were divided more than once. This was
        # found with the help of Claude (Anthropic's AI assistant) and corrected.
        # All methods were scaled by the same factor at each N, so the differences
        # in dB between random, optimal and close-to-optimal sampling are unaffected.
        for name in methods:
            errors[name][i] /= e.num_graphs * e.num_signals

        if log:
            noise = ("" if edge_snr is None
                     else f", edge SNR {edge_snr:g} dB, {e.num_graphs} noisy graph(s)")
            log(f"[{i + 1}/{len(e.sizes)}] N={n}{noise} ({time.time() - start:.1f} s)")
    return errors


def _summed_errors(e, A, base_set, edge_snr, rng, py_rng):
    """Reconstruction errors on one graph, summed over ``e.num_signals`` signals."""
    n = A.shape[0]
    m = round(e.sampling_rate * n)                    # number of samples
    k = m - round(e.bandwidth_gap * m)                # bandwidth of the signals

    sets = {"random": random_sampling_set(n, m, py_rng)}
    if n == e.base and edge_snr is None:              # this graph is the small graph
        sets["anis"] = sets["transfer"] = base_set
    else:
        sets["transfer"] = transfer_sampling_set(base_set, e.base, n, m)
        if e.run_anis:
            sets["anis"] = anis_sampling_set(A, m)
    methods = METHODS if e.run_anis else ("transfer", "random")

    _, U = np.linalg.eigh(laplacian(A))
    reconstruct = {name: Reconstructor(U, sets[name], k) for name in methods}
    totals = dict.fromkeys(methods, 0.0)
    for _ in range(e.num_signals):
        x = random_signal(U, k, rng, e.coefficient_std, e.exponential_tail)
        for name in methods:
            samples = awgn(x[sets[name]], e.sample_snr_db, rng)
            totals[name] += np.linalg.norm(reconstruct[name](samples) - x) / np.sqrt(n)
    return totals


def to_db(error):
    """Error in decibels, 20 log10(error)."""
    return 20 * np.log10(error)


def save_results(path, experiment, errors):
    """Save the errors and all settings to an .npz file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, settings=json.dumps(asdict(experiment)), **errors)


def load_results(path):
    """Read a result file. Returns ``(experiment, errors)``."""
    with np.load(path) as data:
        settings = json.loads(str(data["settings"]))
        errors = {name: data[name] for name in METHODS if name in data}
    settings = {k: tuple(v) if isinstance(v, list) else v for k, v in settings.items()}
    return Experiment(**settings), errors
