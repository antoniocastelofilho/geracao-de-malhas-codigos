import numpy as np
from scipy.optimize import nnls


def heights(first, ratio, n):
    """Distances from the layers to the wall."""
    return first * np.cumsum(ratio ** np.arange(n))


def direction(N):
    """The unit vector d with the largest possible value of
    min N[i] . d, and that value: the point of the convex
    hull of the N[i] closest to the origin."""
    M = 1e4
    A = np.vstack([N.T, np.full(len(N), M)])
    z = nnls(A, np.array([0, 0, 0, M]))[0]
    z = N.T @ (z / z.sum())
    r = np.linalg.norm(z)
    return (z / r, r) if r > 1e-6 else (z, 0.0)


def normals(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]],
                 P[T[:, 2]] - P[T[:, 0]])
    return n / np.linalg.norm(n, axis=1)[:, None]


def directions(P, T, rounds=0):
    """Direction of each vertex. The rounds bring
    neighboring directions closer, without losing the
    slack."""
    N, em = normals(P, T), [[] for _ in P]
    for i, t in enumerate(T.tolist()):
        for v in t:
            em[v].append(i)
    D, r = map(np.array, zip(*(direction(N[e]) for e in em)))
    nbr = [np.setdiff1d(T[e], v) for v, e in enumerate(em)]
    for _ in range(rounds):
        for v, e in enumerate(em):
            d = D[v] + D[nbr[v]].mean(0)
            d /= np.linalg.norm(d)
            if (N[e] @ d).min() > .8 * r[v]:
                D[v] = d
    return D, r


def reach(P, T, D):
    """How far the prisms of each triangle are valid: the
    smallest positive root of three polynomials."""
    a, b = (P[T[:, k]] - P[T[:, 0]] for k in (1, 2))
    p, q = (D[T[:, k]] - D[T[:, 0]] for k in (1, 2))
    s = np.full(len(T), np.inf)
    for k in range(3):
        d = D[T[:, k]]
        c = [np.sum(x * d, axis=1) for x in (
            np.cross(p, q), np.cross(a, q) + np.cross(p, b),
            np.cross(a, b))]
        for m, c2 in enumerate(np.stack(c, 1)):
            r = np.roots(c2)
            r = r[np.abs(r.imag) < 1e-12].real
            s[m] = min([s[m], *r[r > 0]]) * (c2[2] > 0)
    return s


def prisms(P, T, D, s):
    """Layers of prisms between the distances s."""
    n = len(P)
    X = np.vstack([P] + [P + t * D for t in s])
    W = np.vstack([np.c_[T + n*i, T + n*(i + 1)]
                   for i in range(len(s))])
    return X, W


def cut(W):
    """Three tetrahedra per prism, with the smallest index
    rule."""
    from stuffing import prism
    return np.array([t for w in W.tolist()
                     for t in prism(w[:3], w[3:])])
