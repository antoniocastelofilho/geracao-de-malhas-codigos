import numpy as np
from scipy.sparse.linalg import splu
from laplace import laplacian
from springs import height
from move import equilibrium


def normal(X):
    """Derivative of the area of the polygon X with respect
    to each vertex: outward normal times the length."""
    d = np.roll(X, -1, 0) - np.roll(X, 1, 0)
    return np.c_[d[:, 1], -d[:, 0]] / 2


def curvature(X):
    """Derivative of the length divided by that of the area."""
    d = np.roll(X, -1, 0) - X
    t = d / np.hypot(*d.T)[:, None]
    N = normal(X)
    return np.sum((np.roll(t, 1, 0) - t) * N, 1) / np.sum(
        N * N, 1)


class Drop:
    """Plane drop with density 1 and surface tension 1. The
    first n vertices of the mesh form the boundary."""

    def __init__(self, P, T, n, conserve=True):
        self.P, self.T, self.n = P, T, n
        self.fi, self.conserve = np.zeros(n), conserve

    def flux(self, P, fi):
        """Flux per boundary vertex, with the potential fi
        given there, and kinetic energy."""
        S, n = laplacian(P, self.T)[0].tocsr(), self.n
        u = np.r_[fi, np.zeros(len(P) - n)]
        u[n:] = splu(S[n:, n:].tocsc()).solve(-S[n:, :n] @ fi)
        if self.conserve:
            return S[:n] @ u, u @ (S @ u) / 2
        from adapt import gradient, area   # without residual
        A, G = area(P, self.T), gradient(P, self.T, u)
        k, w = self.T.ravel(), np.repeat(A, 3)
        g = np.stack([np.bincount(k, w * np.repeat(G[:, c], 3),
                                  len(P)) for c in (0, 1)], -1)
        g = (g / np.bincount(k, w, len(P))[:, None])[:n]
        return np.sum(g * normal(P[:n]), 1), u @ (S @ u) / 2

    def rate(self, P, fi):
        """Velocity of the boundary and rate of change of fi
        at each moving vertex."""
        X = P[:self.n]
        N = normal(X)
        l = np.hypot(*N.T)
        v = self.flux(P, fi)[0] / l
        d = np.hypot(*(np.roll(X, -1, 0) - np.roll(X, 1, 0)).T)
        fs = (np.roll(fi, -1) - np.roll(fi, 1)) / d
        return (v / l)[:, None] * N, (
            v**2 - fs**2) / 2 - curvature(X)

    def step(self, dt):
        """Fourth order Runge-Kutta; the mesh inside follows
        the boundary with height springs."""
        A = height(self.P, self.T)
        c = np.arange(self.n)
        carry = lambda d: self.P + equilibrium(A, c, d, 2)
        k = [self.rate(self.P, self.fi)]
        for h in (.5, .5, 1):
            v, f = k[-1]
            k.append(self.rate(carry(h * dt * v),
                               self.fi + h * dt * f))
        w = (1 / 6, 1 / 3, 1 / 3, 1 / 6)
        self.P = carry(dt * sum(a * v for a, (v, _) in
                               zip(w, k)))
        self.fi = self.fi + dt * sum(
            a * f for a, (_, f) in zip(w, k))

    def measures(self):
        """Area, energy and integral of x^2 - y^2, which
        measures how elongated the drop is."""
        X = self.P[:self.n]
        Y = np.roll(X, -1, 0)
        w = X[:, 0]*Y[:, 1] - X[:, 1]*Y[:, 0]
        l = np.hypot(*(Y - X).T).sum()
        m = np.sum(w[:, None]*(X*X + X*Y + Y*Y), 0) / 12
        return (w.sum() / 2, l
                + self.flux(self.P, self.fi)[1], m[0] - m[1])
