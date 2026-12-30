import numpy as np
from delaunay3 import FACES


def dihedrals(P, T):
    """The six dihedral angles of each tetrahedron, in
    degrees."""
    X = P[T]
    N = []
    for i, j, k in FACES:
        n = np.cross(X[:, j] - X[:, i], X[:, k] - X[:, i])
        r = np.linalg.norm(n, axis=1)[:, None]
        N.append(n / np.maximum(r, 1e-300))
    c = [-np.sum(N[i] * N[j], axis=1)
         for i in range(4) for j in range(i)]
    return np.degrees(np.arccos(np.clip(c, -1, 1))).T


def grade(P, T):
    """Smallest sine of the dihedral angles, or -1 if there
    is a negative volume."""
    a, b, c, d = (P[T[:, k]] for k in range(4))
    v = np.sum(np.cross(b - a, c - a) * (d - a), axis=1)
    if v.min() <= 0:
        return -1.0
    return np.sin(np.radians(dihedrals(P, T))).min()


def improve3(P, T, project, steps=10, target=25.0):
    """Moves vertices of the worst tetrahedra when that
    raises the grade of their star. The border vertices
    go back to the surface by the function project(x)."""
    P, T = np.array(P), np.array(T)
    g = np.random.default_rng(0)
    star = [[] for _ in P]
    for k, t in enumerate(T.tolist()):
        for v in t:
            star[v].append(k)
    F = np.sort(np.vstack([np.delete(T, k, axis=1)
                           for k in range(4)]), axis=1)
    F, n = np.unique(F, axis=0, return_counts=True)
    rim = set(F[n == 1].ravel().tolist())
    for _ in range(steps):
        D = dihedrals(P, T)
        bad = (D.min(1) < target) | (D.max(1) > 180 - target)
        for v in np.unique(T[bad]).tolist():
            E = T[star[v]]
            q, x = grade(P, E), P[v].copy()
            r = np.linalg.norm(P[E] - x, axis=2).max() / 4
            for k in range(12):
                y = x + r * 0.7**k * g.normal(size=3)
                P[v] = project(y) if v in rim else y
                s = grade(P, E)
                if s > q:
                    q, x = s, P[v].copy()
            P[v] = x
    return P
