from itertools import permutations, product
import numpy as np


class J1a:
    """Blocks (r, g) of the J1a triangulation: level r and
    position g in a grid of n[0] x n[1] x ... blocks of
    side L."""

    def __init__(self, n, a, L):
        self.n, self.a, self.L = n, np.array(a), L
        self.m = m = len(n)
        self.blocks = {(0, g)
                       for g in product(*map(range, n))}
        self.dirs = [d for d in product((-1, 0, 1), repeat=m)
                     if any(d)]

    def subdivide(self, b):
        self.blocks.remove(b)
        children = [(b[0] + 1, tuple(2*x + d for x, d
                                   in zip(b[1], e)))
                  for e in product((0, 1), repeat=self.m)]
        self.blocks.update(children)
        return children

    def find(self, r, g):
        """Level of the block that covers the cell (r, g); r
        + 1 if it was split; None if it is outside."""
        if any(not 0 <= x < k << r
               for x, k in zip(g, self.n)):
            return None
        for s in range(r, -1, -1):
            v = tuple(x >> (r - s) for x in g)
            if (s, v) in self.blocks:
                return s
        return r + 1

    def refine(self, big, nmax):
        """Splits b while big(center, side); then requires
        that blocks that touch differ by at most one
        level."""
        stack = list(self.blocks)
        while stack:
            r, g = b = stack.pop()
            s = self.L / 2**r
            if r < nmax and big(
                    self.a + s * (np.array(g) + .5), s):
                stack += self.subdivide(b)
        stack = list(self.blocks)
        while stack:
            r, g = b = stack.pop()
            for d in self.dirs * (b in self.blocks):
                v = tuple(x + y for x, y in zip(g, d))
                s = self.find(r, v)
                if s is not None and s < r - 1:
                    v = tuple(x >> (r - s) for x in v)
                    stack += self.subdivide((s, v)) + [b]

    def refined(self, r, g):
        """Labels of the faces of the block that are
        refined."""
        F = set()
        for d in self.dirs:
            axes = [i for i in range(self.m) if d[i]]
            for e in product(*({0, x} for x in d)):
                v = tuple(x + y for x, y in zip(g, e))
                if (any(e) and len(axes) < self.m
                        and self.find(r, v) == r + 1):
                    F.add(frozenset(
                        d[i] * (i + 1) for i in axes))
        return F


def simplexes(m, F=()):
    """Simplexes of the block [-2, 2]^m with refined faces
    F."""
    S, e = [], 2 * np.eye(m, dtype=int)
    for p in permutations(range(m)):
        for s in product((1, -1), repeat=m):
            rot = [s[i] * (i + 1) for i in p]
            h = next((k for k in range(1, m) if any(
                f <= set(rot[:k]) for f in F)), m)
            for t in product((1, -1), repeat=m - h):
                v = [np.zeros(m, int)]
                for i in p[:h]:        # up to the refined face
                    v.append(v[-1] + s[i] * e[i])
                for i in p[h:]:        # center of its part
                    v[h] = v[h] + s[i] * e[i] // 2
                for i, x in zip(p[h:], t):
                    v.append(v[-1] + x * e[i] // 2)
                S.append(v)
    return np.array(S)


def mesh(J):
    """Vertices and simplexes of all the blocks."""
    kinds, S = {}, []
    N = 4 << max(r for r, _ in J.blocks)
    for r, g in sorted(J.blocks):
        F = frozenset(J.refined(r, g))
        if F not in kinds:
            kinds[F] = simplexes(J.m, F) + 2
        S.append((kinds[F] + 4 * np.array(g))
                 * (N >> r) // 4)
    V, S = np.unique(np.concatenate(S).reshape(-1, J.m),
                     axis=0, return_inverse=True)
    return J.a + J.L * V / N, S.reshape(-1, J.m + 1)
