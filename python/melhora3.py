import numpy as np
from delaunay3 import FACES


def diedros(P, T):
    """Os seis diedros de cada tetraedro, em graus."""
    X = P[T]
    N = []
    for i, j, k in FACES:
        n = np.cross(X[:, j] - X[:, i], X[:, k] - X[:, i])
        r = np.linalg.norm(n, axis=1)[:, None]
        N.append(n / np.maximum(r, 1e-300))
    c = [-np.sum(N[i] * N[j], axis=1)
         for i in range(4) for j in range(i)]
    return np.degrees(np.arccos(np.clip(c, -1, 1))).T


def nota(P, T):
    """Menor seno dos diedros, ou -1 se há volume
    negativo."""
    a, b, c, d = (P[T[:, k]] for k in range(4))
    v = np.sum(np.cross(b - a, c - a) * (d - a), axis=1)
    if v.min() <= 0:
        return -1.0
    return np.sin(np.radians(diedros(P, T))).min()


def melhora3(P, T, projeta, passos=10, alvo=25.0):
    """Move vértices dos piores tetraedros quando isso
    aumenta a nota da sua estrela. Os vértices da
    fronteira voltam à superfície pela função
    projeta(x)."""
    P, T = np.array(P), np.array(T)
    g = np.random.default_rng(0)
    estrela = [[] for _ in P]
    for k, t in enumerate(T.tolist()):
        for v in t:
            estrela[v].append(k)
    F = np.sort(np.vstack([np.delete(T, k, axis=1)
                           for k in range(4)]), axis=1)
    F, n = np.unique(F, axis=0, return_counts=True)
    borda = set(F[n == 1].ravel().tolist())
    for _ in range(passos):
        D = diedros(P, T)
        ruim = (D.min(1) < alvo) | (D.max(1) > 180 - alvo)
        for v in np.unique(T[ruim]).tolist():
            E = T[estrela[v]]
            q, x = nota(P, E), P[v].copy()
            r = np.linalg.norm(P[E] - x, axis=2).max() / 4
            for k in range(12):
                y = x + r * 0.7**k * g.normal(size=3)
                P[v] = projeta(y) if v in borda else y
                s = nota(P, E)
                if s > q:
                    q, x = s, P[v].copy()
            P[v] = x
    return P
