from itertools import product

FACES = [d for d in product((-1, 0, 1), repeat=3)
         if sum(map(abs, d)) == 1]
EDGES = [d for d in product((-1, 0, 1), repeat=3)
           if sum(map(abs, d)) == 2]


class Octree:
    """Leaves (l, i, j, k) of the unit cube."""

    def __init__(self):
        self.leaves = {(0, 0, 0, 0)}

    def subdivide(self, q):
        self.leaves.remove(q)
        l, i, j, k = q
        children = [(l + 1, 2*i + r, 2*j + s, 2*k + t)
                  for r, s, t in product((0, 1), repeat=3)]
        self.leaves.update(children)
        return children

    def refine(self, big, nmax):
        stack = list(self.leaves)
        while stack:
            q = stack.pop()
            s = 1 / 2**q[0]
            c = tuple(s * (x + .5) for x in q[1:])
            if q[0] < nmax and big(c, s):
                stack += self.subdivide(q)

    def find(self, l, *x):
        if not all(0 <= c < 2**l for c in x):
            return None
        while l >= 0:
            if (l, *x) in self.leaves:
                return (l, *x)
            l, x = l - 1, [c // 2 for c in x]

    def balance(self):
        """Neighbors across a face or an edge: at most one
        level."""
        stack = list(self.leaves)
        while stack:
            q = stack.pop()
            for d in (FACES + EDGES) * (q in self.leaves):
                v = self.find(q[0], *(a + b for a, b
                                      in zip(q[1:], d)))
                if v is not None and v[0] < q[0] - 1:
                    stack += self.subdivide(v) + [q]


def middle(p, q):
    return tuple((x + y) // 2 for x, y in zip(p, q))


def face(c, corners):
    """Triangles of the square with corners c, in a cycle,
    chosen only from the nodes that are on it."""
    m = middle(c[0], c[2])
    e = [middle(c[k], c[(k + 1) % 4]) for k in range(4)]
    if m in corners:                      # the neighbor is smaller
        return [t for k in range(4) for t in
                half((c[k], e[k], m, e[k - 1]))]
    if not any(p in corners for p in e):
        return half(c)
    ring = [p for k in range(4) for p in (c[k], e[k])
            if p in corners]
    return [(m, ring[k - 1], ring[k])
            for k in range(len(ring))]


def half(c):
    """Cuts the square along the diagonal from its smallest
    corner."""
    k = c.index(min(c))
    a, b, d, e = c[k:] + c[:k]
    return [(a, b, d), (a, d, e)]


def tets(O):
    """Each leaf is a cone from its center over the faces."""
    N = 2 ** (max(q[0] for q in O.leaves) + 1)
    corner = lambda q, b: tuple((N >> q[0]) * (x + r)
                               for x, r in zip(q[1:], b))
    corners = {corner(q, b) for q in O.leaves
              for b in product((0, 1), repeat=3)}
    ind, T = {}, []
    no = lambda p: ind.setdefault(p, len(ind))
    for q in sorted(O.leaves):
        p, r = corner(q, (0, 0, 0)), corner(q, (1, 1, 1))
        o = no(middle(p, r))
        for d, s in product(range(3), (0, 1)):
            c = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                b = [u, v]
                b.insert(d, s)
                c.append(corner(q, b))
            if (s == 0) != (d == 1):             # outward
                c.reverse()
            T += [(o, *map(no, t))
                  for t in face(tuple(c), corners)]
    return [tuple(x / N for x in p) for p in ind], T
