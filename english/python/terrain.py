import numpy as np


def interpolate_rbf(P, z, T, X):
    """Piecewise linear interpolant of the values z at the
    points X; outside the triangulation, gives nan."""
    P, X = np.asarray(P), np.asarray(X)
    s = np.full(len(X), np.nan)
    for t in T:
        A = P[t]
        box = ((X >= A.min(0) - 1e-12) &
                 (X <= A.max(0) + 1e-12))
        k = np.flatnonzero(np.all(box, axis=1))
        M = np.linalg.inv(np.c_[A, np.ones(3)])
        tau = np.c_[X[k], np.ones(len(k))] @ M
        d = tau.min(axis=1) > -1e-9
        s[k[d]] = tau[d] @ z[t]
    return s


def energy(P, z, T):
    """Integral of |grad u|^2 of the piecewise linear
    interpolant."""
    A = np.asarray(P)[T]
    B = A[:, 1:] - A[:, :1]
    dz = z[T][:, 1:] - z[T][:, :1]
    g = np.linalg.solve(B, dz[..., None])[..., 0]
    area = np.abs(np.linalg.det(B)) / 2
    return np.sum(np.sum(g**2, axis=1) * area)
