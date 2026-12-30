import math
import numpy as np


def remesh2(P, T, metric, rounds=10):
    """Remeshes a plane mesh so that the edges measure 1 in
    the metric: metric(x) returns a 2 x 2 matrix. The
    boundary is polygonal, and its creases do not move."""
    P = [np.array(p, float) for p in P]
    M = [metric(p) for p in P]
    op, nbr = {}, {}

    def side(a, b):
        u = P[b] - P[a]
        return math.sqrt(u @ (M[a] + M[b]) @ u / 2)

    def grade(t):
        """Quality of the triangle t in the average metric."""
        a, b, c = t
        N = (M[a] + M[b] + M[c]) / 3
        u, v = P[b] - P[a], P[c] - P[a]
        w = v - u
        A = u[0] * v[1] - u[1] * v[0]
        return 2 * math.sqrt(3 * np.linalg.det(N)) * A / (
            u @ N @ u + v @ N @ v + w @ N @ w)

    def put(*Ts):
        for a, b, c in Ts:
            op[a, b], op[b, c], op[c, a] = c, a, b
            for u, v in ((a, b), (b, c), (c, a)):
                nbr.setdefault(u, set()).add(v)
                nbr.setdefault(v, set()).add(u)

    def remove(a, b):
        """Removes the triangle on the left of ab."""
        c = op[a, b]
        for u, v in ((a, b), (b, c), (c, a)):
            del op[u, v]
            if (v, u) not in op:
                nbr[u].discard(v)
                nbr[v].discard(u)
        return c

    def star(v):
        return [(v, b, op[v, b]) for b in list(nbr[v])
                if (v, b) in op]

    def rim(v):
        return [u for u in nbr[v]
                if ((u, v) in op) != ((v, u) in op)]

    def crease(v):
        b = rim(v)
        if len(b) != 2:
            return bool(b)
        u, w = P[b[0]] - P[v], P[b[1]] - P[v]
        A = u[0] * w[1] - u[1] * w[0]
        return u @ w >= 0 or abs(A) > 1e-9 * abs(u @ w)

    def subdivide():
        E = [(side(*e), *e) for e in op
             if e[0] < e[1] or e[::-1] not in op]
        for l, a, b in sorted(E, reverse=True):
            if l <= 4 / 3:
                break
            if (a, b) not in op:
                continue
            m = len(P)
            P.append((P[a] + P[b]) / 2)
            M.append(metric(P[m]))
            for u, v in ((a, b), (b, a)):
                if (u, v) in op:
                    c = remove(u, v)
                    put((u, m, c), (m, v, c))

    def collapse():
        E = [(side(*e), *e) for e in op]
        E += [(l, b, a) for l, a, b in E
              if (b, a) not in op]
        for l, a, b in sorted(E):
            if l >= 0.7:
                break
            if a not in nbr or b not in nbr[a]:
                continue
            outside = ((a, b) in op) != ((b, a) in op)
            if crease(a) or rim(a) and not outside:
                continue
            if len(nbr[a] & nbr[b]) != 2 - outside:
                continue
            olds = star(a)
            news = [(b, u, v) for _, u, v in olds
                     if b not in (u, v)]
            worst = min(.3, *map(grade, olds))
            if (not news or min(map(grade, news)) <= worst
                    or max(side(b, u) for u in nbr[a])
                    > 1.4):
                continue
            for _, u, v in olds:
                remove(a, u)
            del nbr[a]
            put(*news)

    def flip():
        for a, b in list(op):
            if (a, b) not in op or (b, a) not in op:
                continue
            c, d = op[a, b], op[b, a]
            news = [(c, d, b), (d, c, a)]
            worst = min(grade((a, b, c)), grade((b, a, d)))
            if (d not in nbr[c] and
                    side(c, d) < max(4 / 3, side(a, b)) and
                    min(map(grade, news)) > worst + 1e-9):
                remove(a, b)
                remove(b, a)
                put(*news)

    def relax():
        for v in list(nbr):
            if rim(v):
                continue
            E, x, N = star(v), P[v], M[v]
            q = min(map(grade, E))
            w = [(side(v, u), P[u]) for u in nbr[v]]
            y = sum(l * p for l, p in w) / sum(
                l for l, _ in w)
            P[v] = (x + y) / 2
            M[v] = metric(P[v])
            if min(map(grade, E)) < q:
                P[v], M[v] = x, N

    put(*np.asarray(T).tolist())
    for _ in range(rounds):
        for step in (subdivide, collapse, flip, relax):
            step()
    T = np.array([(a, b, c) for (a, b), c in op.items()
                  if a < b and a < c])
    u, i = np.unique(T, return_inverse=True)
    return np.array(P)[u], i.reshape(-1, 3)
