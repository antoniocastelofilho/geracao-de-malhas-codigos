import numpy as np
from scipy.spatial.distance import cdist


def interpolate_rbf(X, d, Y):
    """Takes the displacements d of the points X to the
    points Y, by radial basis functions with the
    distance."""
    m = len(X)
    Q = np.c_[np.ones(m), X]
    k = Q.shape[1]
    M = np.block([[cdist(X, X), Q],
                  [Q.T, np.zeros((k, k))]])
    y = np.r_[d, np.zeros((k, d.shape[1]))]
    c = np.linalg.solve(M, y)
    return cdist(Y, X) @ c[:m] + c[m] + Y @ c[m + 1:]
