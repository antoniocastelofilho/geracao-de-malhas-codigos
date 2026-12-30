import numpy as np
from scipy.sparse import block_diag, coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from mapping import det, matrix


def shell(C, s):
    """Mesh around the closed curve C, counterclockwise: the
    curve taken to the distances s, along the normal."""
    t = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    n = np.stack([t[:, 1], -t[:, 0]], -1)
    n = n / np.linalg.norm(n, axis=1)[:, None]
    return C[:, None] + np.asarray(s)[:, None] * n[:, None]


def distance(C, P):
    """Distance from the points P to the polygon C, negative
    on the inside."""
    a, v = C, np.roll(C, -1, 0) - C
    w = P[..., None, :] - a
    t = np.clip((w * v).sum(-1) / (v * v).sum(-1), 0, 1)
    d = np.linalg.norm(w - t[..., None] * v, axis=-1)
    z = w[..., 1]
    climb = (z >= 0) & (z < v[:, 1])
    descend = (z < 0) & (z >= v[:, 1])
    s = det(np.broadcast_to(v, w.shape), w)
    turn = (climb & (s > 0)).sum(-1) - (
        descend & (s < 0)).sum(-1)
    return np.where(turn != 0, -1, 1) * d.min(-1)


def find(X, ring, P, rounds=40):
    """Cell of the grid X that contains each point of P: the
    indices of the four corners, the weights and whether
    it was found."""
    m, n = X.shape[:2]
    k = cKDTree(X.reshape(-1, 2)).query(P)[1]
    s = np.stack([k // n, k % n], -1) + 1e-3
    fim = np.array([m if ring else m - 1, n - 1])
    for _ in range(rounds):
        if ring:
            s[:, 0] %= m
        s = np.clip(s, 0, fim)
        q = np.minimum(s.astype(int), fim - 1)
        a, b = (s - q).T
        i, j = q.T
        k = np.stack([i * n + j, (i + 1) % m * n + j,
                      (i + 1) % m * n + j + 1,
                      i * n + j + 1], -1)
        w = np.stack([(1 - a) * (1 - b), a * (1 - b),
                      a * b, (1 - a) * b], -1)
        c = X.reshape(-1, 2)[k]
        r = P - (w[..., None] * c).sum(1)
        u = c[:, 1] - c[:, 0], c[:, 2] - c[:, 3]
        v = c[:, 3] - c[:, 0], c[:, 2] - c[:, 1]
        u = u[0] * (1 - b)[:, None] + u[1] * b[:, None]
        v = v[0] * (1 - a)[:, None] + v[1] * a[:, None]
        J = det(u, v)
        if np.all(np.abs(r) < 1e-12):
            break
        d = np.stack([det(r, v) / J, det(u, r) / J], -1)
        s = s + np.clip(d, -1, 1)
    return k, w, np.abs(r).max(1) < 1e-9


class Chimera:
    """A rectangular background X0 and a shell for each
    body. state: 2 boundary, 1 active, -1 receptor, 0
    off. D: diameter of the largest cell. The background
    is cut closer than cutoff to the bodies (D, if not
    given)."""

    def __init__(self, X0, shells, D, cutoff=None):
        self.X = [np.asarray(X0, float), *shells]
        self.P = np.concatenate(
            [X.reshape(-1, 2) for X in self.X])
        t = [0] + [X[..., 0].size for X in self.X]
        self.ini, E = np.cumsum(t), []
        for g, X in enumerate(self.X):
            d = np.array([distance(Y[:, 0], X)
                          for Y in shells])
            if g == 0:
                outside = d.min(0) < (cutoff or D)
                e = np.full(outside.shape, 2)
                e[1:-1, 1:-1] = 1
            else:
                own = d[g - 1].copy()
                d[g - 1] = np.inf
                outside = d.min(0) < own - 2 * D
                e = np.ones(outside.shape, int)
                e[:, 0], e[:, -1] = 2, -1
            e[outside] = 0
            close = np.pad(e > 0, 1)
            if g:
                close[0], close[-1] = close[-2], close[1]
            close = sum(np.roll(close, (i, j), (0, 1))
                        for i in (-1, 0, 1)
                        for j in (-1, 0, 1))[1:-1, 1:-1]
            e[outside & (close > 0)] = -1
            E.append(e.ravel())
        self.state = np.concatenate(E)
        self._donors()

    def _donors(self):
        """For each receptor, four active nodes of another
        mesh. The bodies have precedence over the
        background."""
        r = np.flatnonzero(self.state < 0)
        self.rec = r
        self.donate = np.zeros((len(r), 4), int)
        self.weight = np.zeros((len(r), 4))
        missing = np.ones(len(r), bool)
        owner = np.searchsorted(self.ini, r, "right") - 1
        for g in [*range(1, len(self.X)), 0]:
            z = np.flatnonzero(missing & (owner != g))
            if len(z) == 0:
                continue
            k, w, ok = find(self.X[g], g > 0, self.P[r[z]])
            k = k + self.ini[g]
            ok &= (self.state[k] > 0).all(1)
            z, k, w = z[ok], k[ok], w[ok]
            self.donate[z], self.weight[z] = k, w
            missing[z] = False
        self.orphans = r[missing]

    def system(self):
        """Matrix of the system and area of each active
        node."""
        M = [matrix(X, g > 0) for g, X in enumerate(self.X)]
        A = block_diag([B for B, _ in M]).tocsr()
        a = np.concatenate([F for _, F in M])
        a[self.state != 1] = 0
        n, s = len(a), np.zeros(len(a))
        s[a > 0] = 1 / a[a > 0]
        T = coo_matrix(
            (self.weight.ravel(),
             (np.repeat(self.rec, 4), self.donate.ravel())),
            (n, n))
        return diags(s) @ A + T, a

    def solve_system(self, U, f=0):
        """lap u = f at the active nodes, with the boundary
        values in U, with one or several columns."""
        if len(self.orphans):
            raise ValueError("there are orphan receptors")
        A, _ = self.system()
        e = self.state
        A = A - diags((e != 1).astype(float))
        b = np.where(e == 1, f, np.where(e == 2, -U.T, 0)).T
        return splu(A.tocsc()).solve(b)


def differentiate(X, ring, V):
    """Matrix of the derivative in the direction V, at the
    interior nodes."""
    m, n = X.shape[:2]
    N = np.arange(m * n).reshape(m, n)
    if ring:
        X, N, V = (np.concatenate([Y[-1:], Y, Y[:1]])
                   for Y in (X, N, V))
    a = (X[2:, 1:-1] - X[:-2, 1:-1]) / 2
    b = (X[1:-1, 2:] - X[1:-1, :-2]) / 2
    v, J = V[1:-1, 1:-1], 2 * det(a, b)
    p, q, c = det(v, b) / J, det(a, v) / J, N[1:-1, 1:-1]
    return coo_matrix(
        (np.concatenate([p, -p, q, -q]).ravel(),
         (np.tile(c, (4, 1)).ravel(), np.concatenate(
             [N[2:, 1:-1], N[:-2, 1:-1],
              N[1:-1, 2:], N[1:-1, :-2]]).ravel())),
        (m * n, m * n)).tocsr()


def step(A, u, B, tau, f, U):
    """An implicit step of u_t = lap u + f, from system A to
    system B, in which the bodies have moved. U:
    boundary."""
    u = u.copy()
    new = np.flatnonzero((B.state == 1) & (A.state == 0))
    for g in range(1, len(A.X)):
        k, w, ok = find(A.X[g], True, A.P[new])
        ok &= (A.state[k + A.ini[g]] != 0).all(1)
        k, w = k[ok] + A.ini[g], w[ok]
        u[new[ok]] = (w * u[k]).sum(1)
    M, _ = B.system()
    e = B.state
    G = [differentiate(Y, g > 0, (Y - X) / tau)
         for g, (X, Y) in enumerate(zip(A.X, B.X))]
    G = diags((e == 1).astype(float)) @ block_diag(G)
    S = diags((e == 1) / tau + (e != 1)) - M - G
    b = np.where(e == 1, u / tau + f,
                 np.where(e == 2, U, 0))
    return splu(S.tocsc()).solve(b)
