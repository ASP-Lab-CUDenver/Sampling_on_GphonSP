"""The three sampling methods compared in the paper.

Each function returns an integer array with the indices of the selected nodes.
"""

import numpy as np


def anis_sampling_set(A, m, power=3):
    """Greedy sampling set of Anis, Gadde and Ortega (reference [12] in the paper).

    Starting from the empty set S, repeat m times: take the matrix L^power
    restricted to the nodes not yet in S, find the eigenvector of its smallest
    eigenvalue, and add to S the node where that eigenvector is largest in
    absolute value. Each step raises the estimated cutoff frequency of S.

    Cost: m full eigendecompositions, so O(m n^3). This is what becomes
    impractical on large graphs and what Algorithm 1 avoids.

    Note: in the first step the eigenvector belongs to eigenvalue 0 and is
    constant, so the first node is decided by floating-point round-off. The
    selected set may therefore differ between machines or library versions.

    Parameters
    ----------
    A : (n, n) symmetric adjacency matrix
    m : number of nodes to select
    power : exponent applied to the Laplacian (3 in all experiments)
    """
    n = A.shape[0]
    L = np.diag(np.dot(A, np.ones(n))) - A
    L = np.linalg.matrix_power(L, power)
    L = (L + L.T) / 2

    selected = []
    remaining = np.arange(n)
    for _ in range(m):
        reduced = L[np.ix_(remaining, remaining)]
        eigenvalues, eigenvectors = np.linalg.eigh(reduced)
        v = eigenvectors[:, np.argmin(eigenvalues)]
        position = np.argmax(np.abs(v))            # index within `remaining` ...
        selected.append(remaining[position])       # ... converted to a node index
        remaining = np.delete(remaining, position)
    return np.array(selected)


def transfer_sampling_set(base_set, n_base, n, m):
    """Algorithm 1 ("Gphon-Alg"): reuse a small graph's sampling set on a larger graph.

    Node i of the small graph stands for the interval [i/n_base, (i+1)/n_base] of
    [0, 1]. The large graph has n = q * n_base nodes, so that interval contains
    exactly the q nodes i*q, ..., i*q + q - 1. The candidates are all nodes
    covered by the intervals of ``base_set``, and m of them are kept.

    If rounding leaves slightly fewer than m candidates (for example n_base=250,
    n=500 at 5 %: 2*12 = 24 candidates for m = 25), the missing nodes are taken
    from outside the covered intervals.

    ``n`` must be a multiple of ``n_base``.
    """
    if n % n_base:
        raise ValueError(
            f"n={n} is not a multiple of the base size {n_base}; the intervals of "
            "the two graphs would not line up")
    indicator = np.zeros(n_base)
    indicator[base_set] = 1
    covered = np.kron(indicator, np.ones(n // n_base)).astype(np.uint32)
    return np.argsort(covered)[::-1][:m]           # covered nodes come first


def random_sampling_set(n, m, py_rng):
    """m distinct nodes chosen uniformly; ``py_rng`` is a ``random.Random``."""
    return np.array(py_rng.sample(range(n), m))
