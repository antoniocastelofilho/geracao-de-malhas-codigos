import numpy as np

CORNERS = np.array([
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def segments(c, f):
    """Segments of the surface on the face with corners c,
    seen from outside: from each edge where the sign goes
    from - to +, to one where it goes from + to -."""
    p = [x >= 0 for x in f]
    q = p[1:] + p[:1]
    change = lambda a, b: [k for k in range(4)
                         if (p[k], q[k]) == (a, b)]
    climb, descend = change(False, True), change(True, False)
    if len(climb) == 2:
        s = (f[0] * f[2] - f[1] * f[3]) / (f[0] + f[2]
                                           - f[1] - f[3])
        step = 3 if s >= 0 else 1   # value at the saddle
        descend = [(k + step) % 4 for k in climb]
    edge = lambda k: frozenset((c[k], c[(k + 1) % 4]))
    return [(edge(i), edge(j))
            for i, j in zip(climb, descend)]


def fan(c):
    """Triangles of the cycle c of edges, without diagonals
    on faces of the cube; None in place of the center, if
    it is needed."""
    n = len(c)
    face = lambda e, g: any(len({v[k] for v in e | g}) == 1
                            for k in range(3))
    for _ in range(n):
        if not any(face(c[0], c[k])
                   for k in range(2, n - 1)):
            return [(c[0], c[k + 1], c[k])
                    for k in range(1, n - 1)]
        c = c[1:] + c[:1]
    return [(None, c[k], c[k - 1]) for k in range(n)]


def marching_cubes(f, a, h, N):
    """Surface f = 0 in N[0] x N[1] x N[2] cubes of side h.
    An ambiguous face is decided in the same way in the
    two cubes."""
    I = np.indices(np.array(N) + 1).reshape(3, -1).T
    F = f(np.asarray(a) + h * I).reshape(np.array(N) + 1)
    C = np.indices(N).reshape(3, -1).T
    W = F[tuple(np.moveaxis(C[:, None] + CORNERS, -1, 0))]
    change = (W.min(1) < 0) & (W.max(1) >= 0)
    P, T, ind = [], [], {}

    def point(e, cycle):
        if e is None:
            P.append(np.mean([P[ind[g]] for g in cycle], 0))
            return len(P) - 1
        if e not in ind:
            u, v = map(np.array, e)
            r = F[tuple(u)] / (F[tuple(u)] - F[tuple(v)])
            ind[e] = len(P)
            P.append(np.asarray(a) + h * (u + r * (v - u)))
        return ind[e]

    for c, w in zip(C[change], W[change]):
        corner = [tuple(x) for x in (c + CORNERS).tolist()]
        nxt = dict(s for g in FACES for s in segments(
            [corner[k] for k in g], [w[k] for k in g]))
        while nxt:                      # closes the cycles
            e = ini = next(iter(nxt))
            cycle = []
            while True:
                cycle.append(e)
                point(e, None)
                e = nxt.pop(e)
                if e == ini:
                    break
            L = fan(cycle)
            m = point(L[0][0], cycle)
            T += [(m, ind[x], ind[y]) for _, x, y in L]
    return np.array(P), np.array(T)
