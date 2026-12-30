import numpy as np
from scipy.spatial.distance import cdist


def rbf(X, N, delta, rho=0.0):
    """Function s(x) = sum of c_j |x - x_j| + d_0 + d . x,
    with s = 0 at the points X and s = +-delta at a
    distance delta along the normals N. rho > 0 smooths
    noisy data."""
    C = np.vstack([X, X + delta * N, X - delta * N])
    y = np.repeat([0, delta, -delta], len(X))
    m = len(C)
    Q = np.c_[np.ones(m), C]
    A = cdist(C, C) - rho * np.eye(m)
    M = np.block([[A, Q], [Q.T, np.zeros((4, 4))]])
    c = np.linalg.solve(M, np.r_[y, np.zeros(4)])

    def s(x):
        x = np.atleast_2d(x)
        r = [cdist(b, C) @ c[:m] for b in
             np.array_split(x, len(x) // 4000 + 1)]
        return np.concatenate(r) + c[m] + x @ c[m + 1:]
    return s
