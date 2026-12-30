import numpy as np
from scipy.spatial import cKDTree


def lloyd(X, sample, weight, steps=50):
    """Takes each point to the center of mass of its Voronoi
    cell, with the integrals replaced by sums over the
    sample points. Returns the points and the energies."""
    X, energy = X.copy(), []
    for _ in range(steps):
        d, i = cKDTree(X).query(sample)
        energy.append(np.sum(weight * d**2) / np.sum(weight))
        m = np.bincount(i, weight, len(X))
        filled = m > 0
        for k in range(X.shape[1]):
            s = np.bincount(i, weight * sample[:, k], len(X))
            X[filled, k] = s[filled] / m[filled]
    return X, energy
