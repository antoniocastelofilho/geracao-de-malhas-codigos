from itertools import product
import numpy as np


def poisson(X, N, a, L, n):
    """Function whose gradient is closest to the spread
    normals N, on a periodic n x n x n grid of the cube
    with corner a and side L. The surface is its zero
    level."""
    h, W = L / n, np.zeros((3, n, n, n))

    def corners(x):
        """The eight nodes around x and their weights."""
        u = (np.atleast_2d(x) - a) / h
        i = np.floor(u).astype(int)
        for c in product((0, 1), repeat=3):
            w = np.where(c, u - i, 1 - u + i).prod(axis=1)
            yield tuple(((i + c) % n).T), w

    for i, w in corners(X):
        for d in range(3):
            np.add.at(W[d], i, w * N[:, d])
    k = 2 * np.pi * np.fft.fftfreq(n, h)
    K = np.array(np.meshgrid(k, k, k, indexing="ij"))
    K2 = np.sum(K**2, axis=0)
    G = np.exp(-K2 * (1.5 * h)**2 / 2)   # smoothing
    K2[0, 0, 0] = 1
    div = sum(1j * K[d] * np.fft.fftn(W[d])
              for d in range(3))
    chi = np.fft.ifftn(-div * G / K2).real
    f = lambda x: sum(w * chi[i] for i, w in corners(x))
    level = f(X).mean()
    return lambda x: f(x) - level
