from itertools import permutations
import numpy as np


def simplexo(v, p):
    """Vértices do simplexo (v, p) da triangulação K1."""
    S = [tuple(v)]
    for i in p:
        w = list(S[-1])
        w[i] += 1
        S.append(tuple(w))
    return S


def localiza(x):
    """Simplexo que contém x e coordenadas
    baricêntricas."""
    v = np.floor(x).astype(int)
    r = np.asarray(x) - v
    p = np.argsort(-r, kind="stable")
    r = np.r_[1.0, r[p], 0.0]
    lam = r[:-1] - r[1:]
    return tuple(v.tolist()), tuple(p.tolist()), lam


def pivota(v, p, i):
    """Vizinho de (v, p) pela face oposta ao vértice i."""
    v, n = list(v), len(p)
    if i == 0:
        v[p[0]] += 1
        return tuple(v), p[1:] + p[:1]
    if i == n:
        v[p[-1]] -= 1
        return tuple(v), p[-1:] + p[:-1]
    return tuple(v), (*p[:i-1], p[i], p[i-1], *p[i+1:])


def grade(a, h, N):
    """Vértices e tetraedros da K1 em N[0] x N[1] x N[2]
    cubos de lado h, a partir do canto a."""
    N = np.array(N)
    I = np.indices(N + 1).reshape(3, -1).T
    C = np.indices(N).reshape(3, -1).T
    K = np.array([simplexo((0, 0, 0), p)
                  for p in permutations(range(3))])
    a1, a2 = N[1] + 1, N[2] + 1
    passo = np.array([a1 * a2, a2, 1])
    S = (C[:, None, None] + K) @ passo
    return np.asarray(a) + h * I, S.reshape(-1, 4)
