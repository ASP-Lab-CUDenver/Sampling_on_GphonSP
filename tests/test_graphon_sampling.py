"""Run from the project folder:  python -m pytest tests"""

import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graphon_sampling.experiments import PRESETS, load_results, run, save_results
from graphon_sampling.graphons import GRAPHONS
from graphon_sampling.graphs import adjacency_from_graphon, cell_integrals, laplacian
from graphon_sampling.sampling import (anis_sampling_set, random_sampling_set,
                                       transfer_sampling_set)
from graphon_sampling.signals import Reconstructor, random_signal

SMALL = replace(PRESETS["bwm2"], sizes=(40, 80, 120), sampling_rate=0.3, num_signals=10, seed=0)


@pytest.mark.parametrize("name", ["sum", "squares", "max", "minmax"])
def test_cell_integrals(name):
    n, W = 20, GRAPHONS[name]
    exact = np.array([[integrate.dblquad(lambda y, x: W(x, y), r / n, (r + 1) / n,
                                         s / n, (s + 1) / n)[0]
                       for s in range(n)] for r in range(n)])
    assert np.abs(cell_integrals(W, n) - exact).max() < 1e-6 * exact.max()


@pytest.mark.parametrize("name", ["sin100", "sincos64", "sincos10"])
def test_cell_integrals_with_creases(name):
    # |sin| and |cos| have creases inside the cells, which limits the accuracy.
    W = GRAPHONS[name]
    fine = cell_integrals(W, 250, order=20)
    assert np.abs(cell_integrals(W, 250) - fine).max() < 0.01 * fine.max()


def test_average_does_not_depend_on_later_graphs():
    short = run(replace(SMALL, sizes=(40,)), log=None)
    long = run(SMALL, log=None)
    for name in short:
        assert long[name][0] == pytest.approx(short[name][0], rel=1e-12)


def test_average_over_noisy_graphs():
    noisy = replace(SMALL, sizes=(60, 60), edge_snr_db=(10, 10))
    separate = run(noisy, log=None)                     # two graphs, reported one by one
    averaged = run(replace(noisy, sizes=(60,), edge_snr_db=(10,), num_graphs=2), log=None)
    for name in separate:
        assert averaged[name][0] == pytest.approx(separate[name].mean(), rel=1e-12)


def test_exact_recovery_without_noise():
    A = adjacency_from_graphon(GRAPHONS["sum"], 60)
    _, U = np.linalg.eigh(laplacian(A))
    nodes = anis_sampling_set(A, 18)
    x = random_signal(U, 16, np.random.RandomState(0))
    np.testing.assert_allclose(Reconstructor(U, nodes, 16)(x[nodes]), x, atol=1e-8)


def test_sampling_sets():
    nodes = anis_sampling_set(adjacency_from_graphon(GRAPHONS["max"], 40), 12)
    assert len(set(nodes)) == 12
    np.testing.assert_array_equal(np.sort(transfer_sampling_set([1, 3], 5, 15, 6)),
                                  [3, 4, 5, 9, 10, 11])
    assert len(set(random_sampling_set(50, 10, random.Random(0)))) == 10


def test_each_graph_gets_its_own_edge_noise():
    W, rng = GRAPHONS["sum"], np.random.RandomState
    clean = adjacency_from_graphon(W, 50)
    deviation = [np.abs(adjacency_from_graphon(W, 50, snr, rng(0)) - clean).mean()
                 for snr in (10, 15, 20, 25)]
    assert deviation == sorted(deviation, reverse=True)


def test_sizes_must_be_multiples_of_small_graph():
    with pytest.raises(ValueError):
        replace(SMALL, sizes=(1500, 2000))


def test_save_and_load(tmp_path):
    errors = run(SMALL, log=None)
    save_results(tmp_path / "r.npz", SMALL, errors)
    experiment, loaded = load_results(tmp_path / "r.npz")
    assert experiment == SMALL
    for name in errors:
        np.testing.assert_array_equal(loaded[name], errors[name])
