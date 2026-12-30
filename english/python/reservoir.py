import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from laplace import laplacian


def bernoulli(x):
    """x / (exp(x) - 1), with the value 1 at zero."""
    y = np.where(np.abs(x) < 1e-6, 1.0, x)
    return np.where(np.abs(x) < 1e-6, 1 - x / 2,
                    y / np.expm1(y))


def volumes(P, T, h):
    """Water that belongs to each vertex: a third of that of
    each triangle around it."""
    u, v = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    A = (u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]) / 2
    V = A * h[T].mean(1) / 3
    return np.bincount(T.ravel(), np.repeat(V, 3), len(P))


class Reservoir:
    """Transport in water of depth h. inflow and outflow:
    flow rate at each vertex; D: diffusion. The weights
    of the edges cannot be smaller than the last number."""

    def __init__(self, P, T, h, inflow, outflow, D, smallest=1e-3):
        n = len(P)
        self.V, self.outflow = volumes(P, T, h), outflow
        S = laplacian(P, T)[0].tocoo()
        k = S.row != S.col
        i, j = S.row[k], S.col[k]
        g = np.maximum(-S.data[k], smallest) * (h[i] + h[j]) / 2
        G = coo_matrix((g, (i, j)), (n, n))
        L = diags(np.asarray(G.sum(1)).ravel()) - G
        b = inflow - outflow
        self.fi = np.zeros(n)
        self.fi[1:] = splu(L.tocsc()[1:, 1:]).solve(b[1:])
        q = g * (self.fi[i] - self.fi[j])      # from i to j
        d = D * g
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(g > 0, (self.fi[i] - self.fi[j]) / D,
                         0.0)
        goes, comes = d * bernoulli(-p), d * bernoulli(p)
        self.q = coo_matrix((q, (i, j)), (n, n)).tocsr()
        self.M = (coo_matrix((-comes, (i, j)), (n, n)) + diags(
            np.bincount(i, goes, n) + outflow)).tocsc()

    def concentration(self, source, k=0.0):
        """Concentration at each vertex, with the given
        source and decay at rate k."""
        A = self.M + k * diags(self.V)
        return splu(A.tocsc()).solve(source)

    def age(self):
        """How long ago the water at each place arrived."""
        return self.concentration(self.V)

    def influence(self, weight, k=0.0):
        """How much each source vertex contributes to the
        average concentration with the given weights."""
        A = (self.M + k * diags(self.V)).T
        return splu(A.tocsc()).solve(weight)


def choose(g, source, area, goal):
    """Fraction to clear at each vertex so as to reduce by
    goal the sum of g * source, with the smallest area."""
    gain = g * source
    x, missing = np.zeros(len(g)), goal
    for i in np.argsort(-gain / area):
        if missing <= 0 or gain[i] <= 0:
            break
        x[i] = min(1.0, missing / gain[i])
        missing -= x[i] * gain[i]
    return x
