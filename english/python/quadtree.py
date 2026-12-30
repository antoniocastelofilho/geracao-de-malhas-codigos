SIDES = ((0, -1), (1, 0), (0, 1), (-1, 0))


class Quadtree:
    """Leaves (l, i, j) of the square with corner a and side
    L: level, column and row."""

    def __init__(self, a=(0.0, 0.0), L=1.0):
        self.a, self.L, self.leaves = a, L, {(0, 0, 0)}

    def box(self, q):
        """Center and side of the cell q."""
        l, i, j = q
        s = self.L / 2**l
        return (self.a[0] + s * (i + .5),
                self.a[1] + s * (j + .5)), s

    def subdivide(self, q):
        l, i, j = q
        self.leaves.remove(q)
        children = [(l + 1, 2*i + r, 2*j + s)
                  for s in (0, 1) for r in (0, 1)]
        self.leaves.update(children)
        return children

    def refine(self, big, nmax):
        """Splits q while big(center, side) and l < nmax."""
        stack = list(self.leaves)
        while stack:
            q = stack.pop()
            if q[0] < nmax and big(*self.box(q)):
                stack += self.subdivide(q)

    def find(self, l, i, j):
        """Leaf that contains the cell, or None if it is
        outside the square or was split."""
        if not (0 <= i < 2**l and 0 <= j < 2**l):
            return None
        while l >= 0:
            if (l, i, j) in self.leaves:
                return l, i, j
            l, i, j = l - 1, i // 2, j // 2

    def balance(self):
        """Leaves that are neighbors across an edge: at most
        one level."""
        stack = list(self.leaves)
        while stack:
            q = stack.pop()
            for x, y in SIDES * (q in self.leaves):
                v = self.find(q[0], q[1] + x, q[2] + y)
                if v is not None and v[0] < q[0] - 1:
                    stack += self.subdivide(v) + [q]
