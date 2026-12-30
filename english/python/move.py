import numpy as np
from scipy.sparse.linalg import spsolve


def equilibrium(A, fixed, d, D):
    """Displacements that minimize |A x|^2 with the values d
    at the fixed vertices."""
    A = A.tocsc()
    f = np.asarray(fixed)[:, None]
    f = (D * f + np.arange(D)).ravel()
    x = np.zeros(A.shape[1])
    x[f] = d.ravel()
    r = np.setdiff1d(np.arange(len(x)), f)
    L = A[:, r]
    b = -(L.T @ (A[:, f] @ x[f]))
    x[r] = spsolve((L.T @ L).tocsc(), b)
    return x.reshape(-1, D)


def oriented(P, T):
    """Do all the elements have positive area or volume?"""
    E = P[T[:, 1:]] - P[T[:, :1]]
    return np.linalg.det(E).min() > 0


def move(P, T, fixed, target, springs, step=0.05, smallest=1e-4):
    """Takes the fixed vertices to target(1) along the path
    target(s) and the others to equilibrium. The step is
    halved if some element is inverted. Returns the
    positions and the s that was reached."""
    s = 0.0
    while s < 1:
        h = min(step, 1 - s)
        A = springs(P, T)
        while True:
            d = equilibrium(A, fixed, target(s + h) - P[fixed],
                           P.shape[1])
            if oriented(P + d, T):
                break
            h /= 2
            if h < smallest:
                return P, s
        P, s = P + d, (s + h if s + h < 1 - 1e-12 else 1)
    return P, s
