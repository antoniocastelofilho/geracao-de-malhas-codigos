# faces of each kind of cell, seen from outside,
# counterclockwise; the base is numbered so that the top
# sees it counterclockwise, and then the top
FACES = {
    4: ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
    5: ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4),
        (3, 0, 4)),
    6: ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4),
        (2, 0, 3, 5)),
    8: ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))}


def key(f):
    """The face, starting at its smallest vertex."""
    k = f.index(min(f))
    return tuple(f[k:] + f[:k])


class Mate3:
    """Mesh of tetrahedra, pyramids, prisms and hexahedra:
    face[h] is the half-face h, cel[h] its cell and
    mate[h] the half-face that coincides with it, or -1."""

    def __init__(self, cells):
        self.cells = [list(map(int, c))
                        for c in cells]
        self.face, self.cel, self.ini = [], [], [0]
        for i, c in enumerate(self.cells):
            for f in FACES[len(c)]:
                self.face.append([c[k] for k in f])
                self.cel.append(i)
            self.ini.append(len(self.face))
        where = {key(f): h
                for h, f in enumerate(self.face)}
        if len(where) < len(self.face):
            raise ValueError("repeated face")
        self.mate = [where.get(key(f[::-1]), -1)
                     for f in self.face]

    def neighbors(self, i, v):
        """Cells that touch the cell i at a face that
        contains the vertex v."""
        for h in range(self.ini[i], self.ini[i + 1]):
            if v in self.face[h] and self.mate[h] >= 0:
                yield self.cel[self.mate[h]]

    def star(self, v, i):
        """Cells around the vertex v, starting at i."""
        seen, stack = {i}, [i]
        while stack:
            for j in self.neighbors(stack.pop(), v):
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return seen

    def around(self, a, b, i):
        """Cells around the edge ab, in order, starting at
        i, and whether they go all the way around."""
        def passes(j, output):
            """Face of j with ab, in the given sense."""
            for h in range(self.ini[j], self.ini[j + 1]):
                f = self.face[h]
                if a in f and b in f:
                    k = f.index(output[0])
                    if f[(k + 1) % len(f)] == output[1]:
                        return self.mate[h]

        L = []
        for sense in ((a, b), (b, a)):
            M, j = [], i
            while True:
                M.append(j)
                h = passes(j, sense)
                if h < 0:
                    break
                j = self.cel[h]
                if j == i:
                    return M, True
            L.append(M)
        return L[1][:0:-1] + L[0], False
