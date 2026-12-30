import numpy as np


def point(U, p, B, u):
    """Point of the curve of degree p with knots U and
    control points B, by de Boor's algorithm."""
    U = np.asarray(U, float)
    n = len(U) - p - 2         # last control point
    k = np.searchsorted(U, u, side="right") - 1
    k = min(max(k, p), n)      # U[k] <= u <= U[k + 1]
    d = np.array(B[k - p:k + 1], float)
    for r in range(1, p + 1):
        for j in range(p, r - 1, -1):
            i = k - p + j
            a = (u - U[i]) / (U[i + p + 1 - r] - U[i])
            d[j] = (1 - a) * d[j - 1] + a * d[j]
    return d[p]


def insert_knot(U, p, B, u):
    """Inserts the knot u without changing the curve
    (Boehm)."""
    U, B = np.asarray(U, float), np.asarray(B, float)
    k = np.searchsorted(U, u, side="right") - 1
    Q = []
    for i in range(k - p + 1, k + 1):
        a = (u - U[i]) / (U[i + p] - U[i])
        Q.append((1 - a) * B[i - 1] + a * B[i])
    B = np.vstack([B[:k - p + 1], Q, B[k:]])
    return np.insert(U, k + 1, u), B


def metric(s, h, d=1e-5):
    """Metric of the parameter plane in which the edges that
    measure h(x) on the surface s(u, v) have length 1."""
    def M(x):
        u, v = x
        a = (s(u + d, v) - s(u - d, v)) / (2 * d)
        b = (s(u, v + d) - s(u, v - d)) / (2 * d)
        G = np.array([[a @ a, a @ b], [a @ b, b @ b]])
        return G / h(x)**2
    return M


def patch(U, p, V, q, B, u, v):
    """Point of the surface with control points B[i, j]."""
    return point(V, q, point(U, p, B, u), v)
