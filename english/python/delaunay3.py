from orient3 import on_sphere, orient3

FACES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))


def faces(t):
    """Faces of the tetrahedron t, with the vertex opposite
    to each one."""
    return [(tuple(t[i] for i in f), t[k])
            for k, f in enumerate(FACES)]


def key(f):
    """Rotation of f that starts at the smallest index."""
    k = f.index(min(f))
    return f[k:] + f[:k]


class Delaunay3:
    """Delaunay in space by insertion. op takes each
    oriented face to the vertex that completes its
    tetrahedron. The vertices 0 to 3 belong to a huge
    tetrahedron, which contains everything."""

    def __init__(self, radius):
        r = 60 * radius
        self.P = [(-r, -r, -r), (3*r, -r, -r),
                  (-r, 3*r, -r), (-r, -r, 3*r)]
        self.op = {}
        self.create((0, 1, 2, 3))

    def create(self, t):
        for f, v in faces(t):
            self.op[key(f)] = v
        self.last = t

    def neighbor(self, f):
        """Tetrahedron on the other side of the face f."""
        a, b, c = f
        v = self.op.get(key((a, c, b)))
        return None if v is None else (v, a, c, b)

    def locate(self, p):
        t = self.last
        while True:
            for f, _ in faces(t):
                if orient3(*(self.P[i] for i in f), p) > 0:
                    t = self.neighbor(f)
                    break
            else:
                return t

    def cavity(self, p):
        """Tetrahedra whose sphere contains p and faces of
        the rim."""
        t = self.locate(p)
        C, rim, stack = {frozenset(t): t}, [], [t]
        while stack:
            for f, _ in faces(stack.pop()):
                v = self.neighbor(f)
                if v is None:
                    rim.append(f)
                elif frozenset(v) not in C:
                    q = [self.P[i] for i in v]
                    if on_sphere(*q, p) > 0:
                        C[frozenset(v)] = v
                        stack.append(v)
                    else:
                        rim.append(f)
        return list(C.values()), rim

    def insert(self, p, cavity=None):
        """Inserts p and returns the new tetrahedra."""
        C, rim = cavity or self.cavity(p)
        self.P.append(tuple(map(float, p)))
        for t in C:
            for f, _ in faces(t):
                del self.op[key(f)]
        news = [(len(self.P) - 1, *f) for f in rim]
        for t in news:
            self.create(t)
        return news

    def tets(self):
        return {frozenset((*f, v)): (v, *f)
                for f, v in self.op.items()}.values()
