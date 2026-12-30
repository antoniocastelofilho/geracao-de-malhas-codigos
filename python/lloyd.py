import numpy as np
from scipy.spatial import cKDTree


def lloyd(X, amostra, peso, passos=50):
    """Leva cada ponto ao centro de massa da sua célula de
    Voronoi, com as integrais trocadas por somas nos pontos
    da amostra. Devolve os pontos e as energias."""
    X, energia = X.copy(), []
    for _ in range(passos):
        d, i = cKDTree(X).query(amostra)
        energia.append(np.sum(peso * d**2) / np.sum(peso))
        m = np.bincount(i, peso, len(X))
        cheia = m > 0
        for k in range(X.shape[1]):
            s = np.bincount(i, peso * amostra[:, k], len(X))
            X[cheia, k] = s[cheia] / m[cheia]
    return X, energia
