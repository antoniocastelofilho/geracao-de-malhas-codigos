import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay


def voronoi(P):
    """Tetraedros de Delaunay de P e dos vértices de um
    tetraedro enorme, os vizinhos de cada um e os
    circuncentros."""
    a, d = P.mean(axis=0), 20 * np.ptp(P, axis=0).max()
    E = np.array([[1, 1, 1], [1, -1, -1],
                  [-1, 1, -1], [-1, -1, 1]])
    Q = np.vstack([P, a + d * E])
    D = Delaunay(Q)
    X = Q[D.simplices]
    A = X[:, 1:] - X[:, :1]
    b = np.sum(A**2, axis=2) / 2
    c = np.linalg.solve(A, b[..., None])[..., 0] + X[:, 0]
    return D.simplices, D.neighbors, c


def polos(P, T, c):
    """Direção do polo de cada ponto e distância até ele."""
    v, r = np.zeros_like(P), np.zeros(len(P))
    for k in range(4):
        i = np.flatnonzero(T[:, k] < len(P))
        d = np.linalg.norm(c[i] - P[T[i, k]], axis=1)
        o = i[np.argsort(d)]           # o maior por último
        v[T[o, k]] = c[o] - P[T[o, k]]
    r = np.linalg.norm(v, axis=1)
    return v / r[:, None], r


def candidatos(P, angulo=22.5):
    """Faces cuja aresta dual encontra os cocones dos três
    vértices. Devolve os tetraedros; o tetraedro, o canto
    oposto, o vizinho e os vértices de cada face; e se ela
    é candidata."""
    T, viz, c = voronoi(P)
    v, _ = polos(P, T, c)
    s = np.sin(np.radians(angulo))
    t = np.repeat(np.arange(len(T)), 4)
    k = np.tile(np.arange(4), len(T))
    F = T[t][np.arange(4) != k[:, None]].reshape(-1, 3)
    u = viz[t, k]
    bom = (u >= 0) & (F < len(P)).all(axis=1)
    for j in range(3):
        p = np.where(bom, F[:, j], 0)
        x, y = c[t] - P[p], c[u] - P[p]
        a = np.sum(x * v[p], 1) / np.linalg.norm(x, axis=1)
        b = np.sum(y * v[p], 1) / np.linalg.norm(y, axis=1)
        bom &= (np.minimum(a, b) <= s) & (
            np.maximum(a, b) >= -s)
    return T, t, k, u, F, bom


def fronteira(P, T, viz, dentro):
    """Faces entre tetraedros de dentro e de fora, com a
    normal para fora."""
    t, k = np.nonzero(dentro[:, None] & ~dentro[viz])
    F = T[t][np.arange(4) != k[:, None]].reshape(-1, 3)
    X, o = P[F], P[T[t, k]]              # vértice de dentro
    n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    m = np.sum(n * (X[:, 0] - o), axis=1) < 0
    F[m] = F[m][:, ::-1]
    return F


def cocone(P, angulo=22.5):
    """Reconstrução por cocones. Não usa normais dadas."""
    T, t, k, u, F, bom = candidatos(P, angulo)
    i = ~bom & (u >= 0)                  # passagens abertas
    G = coo_matrix((np.ones(i.sum()), (t[i], u[i])),
                   shape=(len(T), len(T)))
    parte = connected_components(G, directed=False)[1]
    fora = np.isin(parte, parte[(T >= len(P)).any(axis=1)])
    return fronteira(P, T, u.reshape(-1, 4), ~fora)
