import numpy as np
from tutte import parametrize_disk


def solids(U, T):
    """Six times the signed volume of the tetrahedra that
    join the triangles to the origin."""
    return np.linalg.det(U[T])


def spherical(P, T, steps=200):
    """Takes to the sphere a mesh with its topology: removes
    a triangle, uses the plane, comes back by the
    stereographic projection and relaxes; the larger
    triangles pull more."""
    E = P[T[:, 1:]] - P[T[:, :1]]
    k = np.linalg.norm(np.cross(E[:, 0], E[:, 1]),
                       axis=1).argmax()
    X = parametrize_disk(P, np.delete(T, k, 0), "uniform")
    X /= np.median(np.linalg.norm(X, axis=1))
    s = np.sum(X**2, axis=1)
    U = np.c_[2 * X, 1 - s] / (1 + s)[:, None]
    star = [T[(T == i).any(axis=1)]
               for i in range(len(P))]
    for _ in range(steps):
        for i, e in enumerate(star):
            x, d = U[i].copy(), solids(U, e)
            m = np.abs(d) @ U[e].sum(axis=1)
            U[i] = m / np.linalg.norm(m)
            if solids(U, e).min() <= min(d.min(), 0):
                U[i] = x
    return U


def solid_angle(U, T):
    """Sum of the signed areas of the spherical triangles."""
    a, b, c = (U[T[:, k]] for k in range(3))
    ab, bc, ca = (np.sum(x * y, axis=1)
                  for x, y in ((a, b), (b, c), (c, a)))
    return 2 * np.arctan2(solids(U, T),
                          1 + ab + bc + ca).sum()
