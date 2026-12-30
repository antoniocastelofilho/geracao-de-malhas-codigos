import numpy as np
from scipy.spatial import cKDTree


def mls(X, N, h):
    """Average of the heights of x over the tangent planes
    at the points closer than h, with weights (1 - r/h)^4
    (4r/h + 1). It is nan where there are no points
    closer than h."""
    tree = cKDTree(X)

    def f(x):
        x = np.atleast_2d(x)
        s = np.full(len(x), np.nan)
        close = tree.query_ball_point(x, h)
        for i, v in enumerate(close):
            if v:
                r = np.linalg.norm(x[i] - X[v], axis=1) / h
                w = (1 - r)**4 * (4 * r + 1) + 1e-300
                s[i] = w @ np.sum(N[v] * (x[i] - X[v]), 1)
                s[i] /= w.sum()
        return s
    return f
