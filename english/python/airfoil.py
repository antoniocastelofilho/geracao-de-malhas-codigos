import numpy as np
from scipy.sparse.linalg import splu
from adapt import gradient, sides
from laplace import laplacian


class Airfoil:
    """Inviscid flow around a body, with speed 1 far away.
    body: its vertices, counterclockwise, starting at the
    trailing edge."""

    def __init__(self, P, T, body, far):
        self.T, self.body, self.far = T, body, far
        E, V = sides(T)
        de = {tuple(e): t for e, t in zip(
            E[V[:, 1] < 0].tolist(), V[V[:, 1] < 0, 0])}
        self.E = np.c_[body, np.roll(body, -1)]
        self.t = np.array([de[min(a, b), max(a, b)]
                           for a, b in self.E.tolist()])
        self.put(P)

    def put(self, P):
        """Solves the four problems of which any angle is a
        combination."""
        S, n = laplacian(P, self.T)[0].tocsr(), len(P)
        r = np.setdiff1d(np.arange(n),
                         np.r_[self.body, self.far])
        x, y = (P[self.far] - (.25, 0)).T
        Y = np.zeros((n, 4))
        Y[self.far] = np.c_[y, -x, np.log(np.hypot(x, y))
                              / (2 * np.pi), 1 + 0 * x]
        F = splu(S[r][:, r].tocsc())
        Y[r] = F.solve(-S[r][:, self.far] @ Y[self.far])
        self.P, self.Y = P, Y
        self.R = (S @ Y)[self.body].sum(0)
        e = P[self.E[:, 1]] - P[self.E[:, 0]]
        self.l = np.hypot(*e.T)
        self.n = np.c_[e[:, 1], -e[:, 0]] / self.l[:, None]
        G = np.stack([gradient(P, self.T, Y[:, k])[self.t]
                      for k in range(4)], -1)
        self.dn = np.einsum("ed,edk->ek", self.n, G)

    def force(self, alpha, axis):
        """Circulation, force and moment about the axis, per
        unit of dynamic pressure."""
        c = np.array([np.cos(alpha), np.sin(alpha)])
        A = np.array([self.dn[0, 2:] + self.dn[-1, 2:],
                      self.R[2:] - (-1, 0)])
        b = -np.array([self.dn[0, :2] + self.dn[-1, :2],
                       self.R[:2]]) @ c
        g = np.linalg.solve(A, b)
        v = self.dn @ np.r_[c, g]
        f = -((1 - v**2) * self.l)[:, None] * self.n
        m = self.P[self.E].mean(1) - axis
        M = np.sum(m[:, 0]*f[:, 1] - m[:, 1]*f[:, 0])
        return g[0], f.sum(0), M
