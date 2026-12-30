from itertools import product
import numpy as np


def poisson(X, N, a, L, n):
    """Função cujo gradiente mais se aproxima das normais N
    espalhadas, em uma grade periódica n x n x n do cubo de
    canto a e lado L. A superfície é o seu nível zero."""
    h, W = L / n, np.zeros((3, n, n, n))

    def cantos(x):
        """Os oito nós em volta de x e os seus pesos."""
        u = (np.atleast_2d(x) - a) / h
        i = np.floor(u).astype(int)
        for c in product((0, 1), repeat=3):
            w = np.where(c, u - i, 1 - u + i).prod(axis=1)
            yield tuple(((i + c) % n).T), w

    for i, w in cantos(X):
        for d in range(3):
            np.add.at(W[d], i, w * N[:, d])
    k = 2 * np.pi * np.fft.fftfreq(n, h)
    K = np.array(np.meshgrid(k, k, k, indexing="ij"))
    K2 = np.sum(K**2, axis=0)
    G = np.exp(-K2 * (1.5 * h)**2 / 2)   # suavização
    K2[0, 0, 0] = 1
    div = sum(1j * K[d] * np.fft.fftn(W[d])
              for d in range(3))
    chi = np.fft.ifftn(-div * G / K2).real
    f = lambda x: sum(w * chi[i] for i, w in cantos(x))
    nivel = f(X).mean()
    return lambda x: f(x) - nivel
