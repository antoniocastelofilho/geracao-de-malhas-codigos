import numpy as np
from scipy.spatial.distance import cdist


def interpola(X, d, Y):
    """Leva aos pontos Y os deslocamentos d dos pontos X,
    por funções de base radial com a distância."""
    m = len(X)
    Q = np.c_[np.ones(m), X]
    k = Q.shape[1]
    M = np.block([[cdist(X, X), Q],
                  [Q.T, np.zeros((k, k))]])
    y = np.r_[d, np.zeros((k, d.shape[1]))]
    c = np.linalg.solve(M, y)
    return cdist(Y, X) @ c[:m] + c[m] + Y @ c[m + 1:]
