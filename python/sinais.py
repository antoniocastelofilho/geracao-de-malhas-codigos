import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (
    breadth_first_order, minimum_spanning_tree)
from cocone import fronteira, voronoi


def sinais(P):
    """Reconstrução por uma árvore de sinais: marca cada
    tetraedro de Delaunay como de dentro ou de fora."""
    T, viz, c = voronoi(P)
    n, N = len(P), len(T)
    t, k = np.nonzero(viz > np.arange(N)[:, None])
    u = viz[t, k]
    F = T[t][np.arange(4) != k[:, None]].reshape(-1, 3)
    p = F.min(axis=1)                    # um ponto da nuvem
    i = p < n
    t, u, p = t[i], u[i], p[i]
    x, y = c[t] - P[p], c[u] - P[p]
    w = np.sum(x * y, axis=1) / np.sqrt(
        np.sum(x * x, axis=1) * np.sum(y * y, axis=1))
    G = coo_matrix((1.0001 - np.abs(w), (t, u)), (N, N))
    G = minimum_spanning_tree(G)
    s = coo_matrix((np.sign(w), (t, u)), (N, N))
    s = (s + s.T).tocsr()
    raiz = int(np.argmax(T.max(axis=1) >= n))
    ordem, pai = breadth_first_order(G, raiz, False)
    marca = np.ones(N)                   # 1 fora, -1 dentro
    troca = np.ones(N)
    troca[ordem[1:]] = np.asarray(
        s[ordem[1:], pai[ordem[1:]]]).ravel()
    for i in ordem[1:]:
        marca[i] = marca[pai[i]] * troca[i]
    return fronteira(P, T, viz, marca < 0)
