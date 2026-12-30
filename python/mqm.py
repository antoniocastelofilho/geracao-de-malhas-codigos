import numpy as np
from scipy.spatial import cKDTree


def mqm(X, N, h):
    """Média das alturas de x sobre os planos tangentes nos
    pontos a menos de h, com pesos (1 - r/h)^4 (4r/h + 1).
    Vale nan onde não há pontos a menos de h."""
    arvore = cKDTree(X)

    def f(x):
        x = np.atleast_2d(x)
        s = np.full(len(x), np.nan)
        perto = arvore.query_ball_point(x, h)
        for i, v in enumerate(perto):
            if v:
                r = np.linalg.norm(x[i] - X[v], axis=1) / h
                w = (1 - r)**4 * (4 * r + 1) + 1e-300
                s[i] = w @ np.sum(N[v] * (x[i] - X[v]), 1)
                s[i] /= w.sum()
        return s
    return f
