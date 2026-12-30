import numpy as np


def angles(P, T):
    """Angles of each triangle, in degrees, in the plane or
    in space."""
    X, A = np.asarray(P, float)[T], []
    for k in range(3):
        u, v = X[:, k - 2] - X[:, k], X[:, k - 1] - X[:, k]
        c = np.sum(u * v, axis=1)
        s = np.sum(u * u, axis=1) * np.sum(v * v, axis=1)
        A.append(np.arctan2(np.sqrt(np.maximum(
            s - c**2, 0)), c))
    return np.degrees(np.stack(A, axis=1))


def grade(P, T):
    """4 sqrt(3) area / sum of the squares of the edges."""
    c = 1 / np.tan(np.radians(angles(P, T)))
    return np.sqrt(3) / c.sum(axis=1)


def radii(P, T):
    """Twice the inner radius over the outer radius."""
    s = np.sin(np.radians(angles(P, T)) / 2)
    return 8 * s.prod(axis=1)
