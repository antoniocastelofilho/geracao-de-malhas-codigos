import numpy as np


class Mate:
    """Surface made of polygons. The half-edge h leaves the
    vertex orig[h], in the cell cel[h]; mate[h] is the
    one that runs along the same side backwards, or -1."""

    def __init__(self, cells):
        n = [len(c) for c in cells]
        self.ini = np.r_[0, np.cumsum(n)]
        self.orig = np.concatenate(cells).astype(int)
        self.cel = np.repeat(np.arange(len(n)), n)
        self.nxt = np.arange(1, len(self.orig) + 1)
        self.nxt[self.ini[1:] - 1] = self.ini[:-1]
        self.prv = np.argsort(self.nxt)
        a, b = self.orig, self.orig[self.nxt]
        N = a.max() + 1
        forward, backward = a * N + b, b * N + a
        order = np.argsort(forward)
        if (np.diff(forward[order]) == 0).any():
            raise ValueError("repeated side")
        k = np.searchsorted(forward[order], backward)
        k = order[np.minimum(k, len(order) - 1)]
        self.mate = np.where(forward[k] == backward, k, -1)

    def rotate(self, h):
        """Next half-edge around the same vertex,
        counterclockwise, or -1."""
        return self.mate[self.prv[h]]

    def rotate_back(self, h):
        """The same, clockwise."""
        m = self.mate[h]
        return -1 if m < 0 else self.nxt[m]

    def fan(self, h):
        """Half-edges of the fan of h, in order, and whether
        it closes."""
        L, k = [h], self.rotate(h)
        while k >= 0 and k != h:
            L.append(k)
            k = self.rotate(k)
        if k == h:
            return L, True
        before, k = [], self.rotate_back(h)
        while k >= 0:
            before.append(k)
            k = self.rotate_back(k)
        return before[::-1] + L, False

    def fans(self):
        """Dictionary {vertex: list of its fans}."""
        seen = np.zeros(len(self.orig), bool)
        D = {}
        for h, v in enumerate(self.orig.tolist()):
            if not seen[h]:
                L, closed = self.fan(h)
                seen[L] = True
                D.setdefault(v, []).append((L, closed))
        return D

    def check(self):
        """V, E, F, Euler characteristic, number of boundary
        curves and vertices with more than one fan."""
        V = len(np.unique(self.orig))
        free = np.flatnonzero(self.mate < 0)
        E = (len(self.orig) + len(free)) // 2
        F = len(self.ini) - 1
        bads = [v for v, L in self.fans().items()
                 if len(L) > 1]
        missing, curves = set(free.tolist()), 0
        while missing and not bads:
            h, curves = missing.pop(), curves + 1
            while True:          # next side of the boundary
                h = self.nxt[h]
                while self.mate[h] >= 0:
                    h = self.nxt[self.mate[h]]
                if h not in missing:
                    break
                missing.remove(h)
        return V, E, F, V - E + F, curves, bads
