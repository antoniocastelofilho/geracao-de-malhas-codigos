from itertools import permutations
import numpy as np


def simplex(v, p):
    """Vertices of the simplex (v, p) of the K1
    triangulation."""
    S = [tuple(v)]
    for i in p:
        w = list(S[-1])
        w[i] += 1
        S.append(tuple(w))
    return S


def locate(x):
    """Simplex that contains x and barycentric coordinates."""
    v = np.floor(x).astype(int)
    r = np.asarray(x) - v
    p = np.argsort(-r, kind="stable")
    r = np.r_[1.0, r[p], 0.0]
    lam = r[:-1] - r[1:]
    return tuple(v.tolist()), tuple(p.tolist()), lam


def pivot(v, p, i):
    """Neighbor of (v, p) across the face opposite to vertex
    i."""
    v, n = list(v), len(p)
    if i == 0:
        v[p[0]] += 1
        return tuple(v), p[1:] + p[:1]
    if i == n:
        v[p[-1]] -= 1
        return tuple(v), p[-1:] + p[:-1]
    return tuple(v), (*p[:i-1], p[i], p[i-1], *p[i+1:])


def grid(a, h, N):
    """Vertices and tetrahedra of K1 in N[0] x N[1] x N[2]
    cubes of side h, starting at the corner a."""
    N = np.array(N)
    I = np.indices(N + 1).reshape(3, -1).T
    C = np.indices(N).reshape(3, -1).T
    K = np.array([simplex((0, 0, 0), p)
                  for p in permutations(range(3))])
    a1, a2 = N[1] + 1, N[2] + 1
    step = np.array([a1 * a2, a2, 1])
    S = (C[:, None, None] + K) @ step
    return np.asarray(a) + h * I, S.reshape(-1, 4)
