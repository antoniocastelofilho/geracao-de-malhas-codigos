import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay


def voronoi(P):
    """Delaunay tetrahedra of P and of the vertices of a
    huge tetrahedron, the neighbors of each one and the
    circumcenters."""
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


def poles(P, T, c):
    """Direction of the pole of each point and distance to
    it."""
    v, r = np.zeros_like(P), np.zeros(len(P))
    for k in range(4):
        i = np.flatnonzero(T[:, k] < len(P))
        d = np.linalg.norm(c[i] - P[T[i, k]], axis=1)
        o = i[np.argsort(d)]           # the largest one last
        v[T[o, k]] = c[o] - P[T[o, k]]
    r = np.linalg.norm(v, axis=1)
    return v / r[:, None], r


def candidates(P, angle=22.5):
    """Faces whose dual edge meets the cocones of the three
    vertices. Returns the tetrahedra; the tetrahedron,
    the opposite corner, the neighbor and the vertices of
    each face; and whether it is a candidate."""
    T, nbr, c = voronoi(P)
    v, _ = poles(P, T, c)
    s = np.sin(np.radians(angle))
    t = np.repeat(np.arange(len(T)), 4)
    k = np.tile(np.arange(4), len(T))
    F = T[t][np.arange(4) != k[:, None]].reshape(-1, 3)
    u = nbr[t, k]
    good = (u >= 0) & (F < len(P)).all(axis=1)
    for j in range(3):
        p = np.where(good, F[:, j], 0)
        x, y = c[t] - P[p], c[u] - P[p]
        a = np.sum(x * v[p], 1) / np.linalg.norm(x, axis=1)
        b = np.sum(y * v[p], 1) / np.linalg.norm(y, axis=1)
        good &= (np.minimum(a, b) <= s) & (
            np.maximum(a, b) >= -s)
    return T, t, k, u, F, good


def border(P, T, nbr, inside):
    """Faces between inside and outside tetrahedra, with the
    normal pointing out."""
    t, k = np.nonzero(inside[:, None] & ~inside[nbr])
    F = T[t][np.arange(4) != k[:, None]].reshape(-1, 3)
    X, o = P[F], P[T[t, k]]              # inside vertex
    n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    m = np.sum(n * (X[:, 0] - o), axis=1) < 0
    F[m] = F[m][:, ::-1]
    return F


def cocone(P, angle=22.5):
    """Reconstruction by cocones. Does not use given
    normals."""
    T, t, k, u, F, good = candidates(P, angle)
    i = ~good & (u >= 0)                  # open passages
    G = coo_matrix((np.ones(i.sum()), (t[i], u[i])),
                   shape=(len(T), len(T)))
    part = connected_components(G, directed=False)[1]
    outside = np.isin(part, part[(T >= len(P)).any(axis=1)])
    return border(P, T, u.reshape(-1, 4), ~outside)
