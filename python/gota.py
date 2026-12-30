import numpy as np
from scipy.sparse.linalg import splu
from laplace import laplaciano
from molas import altura
from move import equilibrio


def normal(X):
    """Derivada da área do polígono X em relação a cada
    vértice: normal para fora vezes o comprimento."""
    d = np.roll(X, -1, 0) - np.roll(X, 1, 0)
    return np.c_[d[:, 1], -d[:, 0]] / 2


def curvatura(X):
    """Derivada do comprimento dividida pela da área."""
    d = np.roll(X, -1, 0) - X
    t = d / np.hypot(*d.T)[:, None]
    N = normal(X)
    return np.sum((np.roll(t, 1, 0) - t) * N, 1) / np.sum(
        N * N, 1)


class Gota:
    """Gota plana de densidade 1 e tensão superficial 1. Os
    n primeiros vértices da malha formam o contorno."""

    def __init__(self, P, T, n, conserva=True):
        self.P, self.T, self.n = P, T, n
        self.fi, self.conserva = np.zeros(n), conserva

    def fluxo(self, P, fi):
        """Fluxo por vértice do contorno, com o potencial fi
        dado nele, e energia do movimento."""
        S, n = laplaciano(P, self.T)[0].tocsr(), self.n
        u = np.r_[fi, np.zeros(len(P) - n)]
        u[n:] = splu(S[n:, n:].tocsc()).solve(-S[n:, :n] @ fi)
        if self.conserva:
            return S[:n] @ u, u @ (S @ u) / 2
        from adapta import gradiente, area   # sem resíduo
        A, G = area(P, self.T), gradiente(P, self.T, u)
        k, w = self.T.ravel(), np.repeat(A, 3)
        g = np.stack([np.bincount(k, w * np.repeat(G[:, c], 3),
                                  len(P)) for c in (0, 1)], -1)
        g = (g / np.bincount(k, w, len(P))[:, None])[:n]
        return np.sum(g * normal(P[:n]), 1), u @ (S @ u) / 2

    def taxa(self, P, fi):
        """Velocidade do contorno e variação de fi em cada
        vértice que se move."""
        X = P[:self.n]
        N = normal(X)
        l = np.hypot(*N.T)
        v = self.fluxo(P, fi)[0] / l
        d = np.hypot(*(np.roll(X, -1, 0) - np.roll(X, 1, 0)).T)
        fs = (np.roll(fi, -1) - np.roll(fi, 1)) / d
        return (v / l)[:, None] * N, (
            v**2 - fs**2) / 2 - curvatura(X)

    def passo(self, dt):
        """Runge-Kutta de quarta ordem; a malha de dentro
        segue o contorno com molas de altura."""
        A = altura(self.P, self.T)
        c = np.arange(self.n)
        leva = lambda d: self.P + equilibrio(A, c, d, 2)
        k = [self.taxa(self.P, self.fi)]
        for h in (.5, .5, 1):
            v, f = k[-1]
            k.append(self.taxa(leva(h * dt * v),
                               self.fi + h * dt * f))
        w = (1 / 6, 1 / 3, 1 / 3, 1 / 6)
        self.P = leva(dt * sum(a * v for a, (v, _) in
                               zip(w, k)))
        self.fi = self.fi + dt * sum(
            a * f for a, (_, f) in zip(w, k))

    def medidas(self):
        """Área, energia e integral de x^2 - y^2, que mede
        quanto a gota está alongada."""
        X = self.P[:self.n]
        Y = np.roll(X, -1, 0)
        w = X[:, 0]*Y[:, 1] - X[:, 1]*Y[:, 0]
        l = np.hypot(*(Y - X).T).sum()
        m = np.sum(w[:, None]*(X*X + X*Y + Y*Y), 0) / 12
        return (w.sum() / 2, l
                + self.fluxo(self.P, self.fi)[1], m[0] - m[1])
