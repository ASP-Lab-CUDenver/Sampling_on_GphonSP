"""The graphons W : [0,1]^2 -> [0,1] used in the experiments.

All functions are symmetric and vectorised: ``u`` and ``v`` may be arrays.
"""

import numpy as np


def _sin_cos(a):
    return lambda u, v: (np.abs(np.sin(a * u * v)) + np.abs(np.cos(a * u * v))) / 2


GRAPHONS = {
    "sum": lambda u, v: (u + v) / 2,
    "squares": lambda u, v: (u ** 2 + v ** 2) / 2,
    "max": lambda u, v: 1 - np.maximum(u, v),
    "minmax": lambda u, v: np.minimum(u, v) * (1 - np.maximum(u, v)),
    "sin100": lambda u, v: np.abs(np.sin(100 * u * v)),
    "sincos64": _sin_cos(64),
    "sincos10": _sin_cos(10),
}
