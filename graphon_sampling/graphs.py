"""From a graphon to a finite weighted graph."""

import numpy as np


def cell_integrals(graphon, n, order=4, block=256):
    """Integrate a graphon over every cell of the n x n equipartition of [0,1]^2.

    Entry (r, s) is the integral of W over [r/n, (r+1)/n] x [s/n, (s+1)/n].

    All cells are evaluated together with a Gauss-Legendre rule with ``order``
    points per axis. Diagonal cells are split along u = v, because graphons built
    from min(u,v) and max(u,v) have a crease there.

    Parameters
    ----------
    graphon : callable W(u, v), vectorised
    n : int, number of nodes
    order : int, quadrature points per axis and cell
    block : int, rows processed at a time (limits memory for large n)
    """
    t, w = np.polynomial.legendre.leggauss(order)
    t, w = (t + 1) / 2, w / 2                      # rule on [0, 1]
    h = 1.0 / n
    points = ((np.arange(n)[:, None] + t) * h).ravel()   # all n*order abscissae

    cells = np.empty((n, n))
    for start in range(0, n, block):
        stop = min(start + block, n)
        u = points[start * order:stop * order]
        values = graphon(u[:, None], points[None, :])
        values = values.reshape(stop - start, order, n, order)
        cells[start:stop] = np.einsum("iajb,a,b->ij", values, w, w, optimize=True)

    # Diagonal cells: map each triangle to the unit square (Duffy transform).
    corner = np.arange(n)[:, None, None] * h
    a, b = t[:, None], t[None, :]
    far, near = corner + h * a, corner + h * a * b       # near <= far
    weights = w[:, None] * w[None, :] * a
    triangles = graphon(far, near) + graphon(near, far)
    np.fill_diagonal(cells, np.sum(triangles * weights, axis=(1, 2)))
    return cells * h ** 2


def adjacency_from_graphon(graphon, n, edge_snr_db=None, rng=None):
    """Adjacency matrix of the n-node graph of a graphon (method GD1 in the paper).

    Integrates W on every cell, optionally perturbs each weight with noise, scales
    the matrix so that its largest entry is 1, and symmetrises it.

    Parameters
    ----------
    edge_snr_db : float or None
        If given, every weight a is replaced by a + e, where e is Gaussian with
        variance a^2 / (2 * 10^(edge_snr_db/10)); see ``signals.awgn`` for the
        factor 2.
    rng : numpy random generator, required when ``edge_snr_db`` is given
    """
    A = cell_integrals(graphon, n)
    if edge_snr_db is not None:
        variance = A ** 2 / (2 * 10 ** (edge_snr_db / 10))
        A = A + np.sqrt(variance) * rng.standard_normal(A.shape)
    A = A / A.max()
    return (A + A.T) / 2


def laplacian(A):
    """Combinatorial Laplacian L = diag(A 1) - A, symmetrised against round-off."""
    L = np.diag(np.dot(A, np.ones(A.shape[0]))) - A
    return (L + L.T) / 2
