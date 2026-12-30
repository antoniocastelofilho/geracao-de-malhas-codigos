import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (
    breadth_first_order, minimum_spanning_tree)
from cocone import border, voronoi


def signs(P):
    """Reconstruction by a tree of signs: marks each
    Delaunay tetrahedron as inside or outside."""
    T, nbr, c = voronoi(P)
    n, N = len(P), len(T)
    t, k = np.nonzero(nbr > np.arange(N)[:, None])
    u = nbr[t, k]
    F = T[t][np.arange(4) != k[:, None]].reshape(-1, 3)
    p = F.min(axis=1)                    # a point of the cloud
    i = p < n
    t, u, p = t[i], u[i], p[i]
    x, y = c[t] - P[p], c[u] - P[p]
    w = np.sum(x * y, axis=1) / np.sqrt(
        np.sum(x * x, axis=1) * np.sum(y * y, axis=1))
    G = coo_matrix((1.0001 - np.abs(w), (t, u)), (N, N))
    G = minimum_spanning_tree(G)
    s = coo_matrix((np.sign(w), (t, u)), (N, N))
    s = (s + s.T).tocsr()
    root = int(np.argmax(T.max(axis=1) >= n))
    order, parent = breadth_first_order(G, root, False)
    mark = np.ones(N)                   # 1 outside, -1 inside
    flip = np.ones(N)
    flip[order[1:]] = np.asarray(
        s[order[1:], parent[order[1:]]]).ravel()
    for i in order[1:]:
        mark[i] = mark[parent[i]] * flip[i]
    return border(P, T, nbr, mark < 0)
