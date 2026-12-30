import numpy as np
from scipy.sparse.linalg import splu
from adapta import gradiente, lados
from laplace import laplaciano


class Aerofolio:
    """Escoamento sem viscosidade, com velocidade 1 ao
    longe, em volta de um corpo. corpo: vértices dele, em
    sentido anti-horário, a partir do bordo de fuga."""

    def __init__(self, P, T, corpo, longe):
        self.T, self.corpo, self.longe = T, corpo, longe
        E, V = lados(T)
        de = {tuple(e): t for e, t in zip(
            E[V[:, 1] < 0].tolist(), V[V[:, 1] < 0, 0])}
        self.E = np.c_[corpo, np.roll(corpo, -1)]
        self.t = np.array([de[min(a, b), max(a, b)]
                           for a, b in self.E.tolist()])
        self.poe(P)

    def poe(self, P):
        """Resolve os quatro problemas de que qualquer
        ângulo é uma combinação."""
        S, n = laplaciano(P, self.T)[0].tocsr(), len(P)
        r = np.setdiff1d(np.arange(n),
                         np.r_[self.corpo, self.longe])
        x, y = (P[self.longe] - (.25, 0)).T
        Y = np.zeros((n, 4))
        Y[self.longe] = np.c_[y, -x, np.log(np.hypot(x, y))
                              / (2 * np.pi), 1 + 0 * x]
        F = splu(S[r][:, r].tocsc())
        Y[r] = F.solve(-S[r][:, self.longe] @ Y[self.longe])
        self.P, self.Y = P, Y
        self.R = (S @ Y)[self.corpo].sum(0)
        e = P[self.E[:, 1]] - P[self.E[:, 0]]
        self.l = np.hypot(*e.T)
        self.n = np.c_[e[:, 1], -e[:, 0]] / self.l[:, None]
        G = np.stack([gradiente(P, self.T, Y[:, k])[self.t]
                      for k in range(4)], -1)
        self.dn = np.einsum("ed,edk->ek", self.n, G)

    def forca(self, alfa, eixo):
        """Circulação, força e momento em relação ao eixo,
        por unidade de pressão dinâmica."""
        c = np.array([np.cos(alfa), np.sin(alfa)])
        A = np.array([self.dn[0, 2:] + self.dn[-1, 2:],
                      self.R[2:] - (-1, 0)])
        b = -np.array([self.dn[0, :2] + self.dn[-1, :2],
                       self.R[:2]]) @ c
        g = np.linalg.solve(A, b)
        v = self.dn @ np.r_[c, g]
        f = -((1 - v**2) * self.l)[:, None] * self.n
        m = self.P[self.E].mean(1) - eixo
        M = np.sum(m[:, 0]*f[:, 1] - m[:, 1]*f[:, 0])
        return g[0], f.sum(0), M
