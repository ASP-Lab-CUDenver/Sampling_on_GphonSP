"""Bandlimited test signals, noise, and reconstruction from samples.

Throughout, ``U`` holds the Laplacian eigenvectors as columns, ordered by
increasing eigenvalue (low frequencies first).
"""

import numpy as np


def random_signal(U, bandwidth, rng, coefficient_std=0.5, exponential_tail=False):
    """Random low-pass signal with unit norm.

    The Fourier coefficients are Gaussian with mean 1 and standard deviation
    ``coefficient_std``, multiplied by the frequency response h(k), k = 1, ..., n:

        h(k) = 1   for k <= bandwidth,
        h(k) = 0   for k > bandwidth                       (BWM1, BWM2, BWM3), or
        h(k) = exp(-4 (k - bandwidth))  for k > bandwidth  (BWM4, Eq. (31)),
                                        if ``exponential_tail`` is True.
    """
    n = U.shape[0]
    h = np.ones(n)
    h[bandwidth:] = np.exp(-4.0 * np.arange(1, n - bandwidth + 1)) if exponential_tail else 0
    x = np.matmul(U, h * rng.normal(1, coefficient_std, n))
    return x / np.linalg.norm(x)


def awgn(s, snr_db, rng):
    """Add white Gaussian noise to a real vector.

    With P the mean power of ``s`` and N0 = P / 10^(snr_db/10), the noise variance
    is N0/2. That is the convention for real baseband waveforms in communications.
    The ratio (signal power)/(noise variance) is therefore 3 dB higher than
    ``snr_db``: a nominal 20 dB is a measured 23 dB.
    """
    power = sum(abs(s) ** 2) / len(s)
    n0 = power / 10 ** (snr_db / 10)
    return s + np.sqrt(n0 / 2) * rng.standard_normal(s.shape)


class Reconstructor:
    """Least-squares reconstruction from samples on a fixed node set, Eq. (33).

        x_rec = U_k (M U_k)^+ x(S)

    M picks the rows in S, so M U_k is simply ``U[S, :k]``. The pseudo-inverse
    depends only on S and k, so it is computed once and reused for all signals.
    """

    def __init__(self, U, sampling_set, bandwidth):
        self.sampling_set = sampling_set
        self.U_k = U[:, :bandwidth]
        self.pinv = np.linalg.pinv(U[sampling_set, :][:, :bandwidth])

    def __call__(self, samples):
        return np.matmul(self.U_k, np.matmul(self.pinv, samples))
