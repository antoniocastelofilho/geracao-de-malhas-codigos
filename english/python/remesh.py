import math
import numpy as np


def remesh(P, T, h, project, rounds=8):
    """Remeshes a closed smooth surface with edges close to
    h, by local operations. project(x) takes a point back
    to the surface."""
    P = [np.array(p, float) for p in P]
    op, nbr = {}, {}
    crossp = lambda t: np.cross(P[t[1]] - P[t[0]],
                              P[t[2]] - P[t[0]])
    side = lambda a, b: math.dist(P[a], P[b])

    def put(*Ts):
        for a, b, c in Ts:
            op[a, b], op[b, c], op[c, a] = c, a, b
            for u, v in ((a, b), (b, c), (c, a)):
                nbr.setdefault(u, set()).add(v)
                nbr.setdefault(v, set()).add(u)

    def detach(a, b):            # removes the two neighbors
        c, d = op[a, b], op[b, a]
        for e in ((a, b), (b, c), (c, a),
                  (b, a), (a, d), (d, b)):
            del op[e]
        nbr[a].discard(b)
        nbr[b].discard(a)
        return c, d

    def star(v):
        b = a = next(iter(nbr[v]))
        while True:
            yield v, b, op[v, b]
            b = op[v, b]
            if b == a:
                return

    def aligned(olds, news):
        """Do the new triangles face the right side?"""
        n = sum(map(crossp, olds))
        n /= np.linalg.norm(n)
        return all(n @ m > 0.5 * np.linalg.norm(m)
                   for m in map(crossp, news))

    def worst(ts):
        return min(np.linalg.norm(crossp(t)) / sum(
            side(t[k], t[k - 1])**2 for k in range(3))
            for t in ts)

    def subdivide():
        E = [(side(*e), *e) for e in op if e[0] < e[1]]
        for l, a, b in sorted(E, reverse=True):
            if l <= 4 / 3 * h:
                break
            if (a, b) in op:
                m = len(P)
                P.append(project((P[a] + P[b]) / 2))
                c, d = detach(a, b)
                put((a, m, c), (m, b, c),
                    (b, m, d), (m, a, d))

    def collapse():
        E = [(side(*e), *e) for e in op]
        for l, a, b in sorted(E):
            if l >= 4 / 5 * h:
                break
            if ((a, b) not in op or nbr[a] & nbr[b]
                    != {op[a, b], op[b, a]}):
                continue
            olds = list(star(a))
            news = [(b, u, v) for _, u, v in olds
                     if b not in (u, v)]
            if (max(side(b, u) for u in nbr[a]) > 4 / 3 * h
                    or not aligned(olds, news)
                    or len(nbr[op[a, b]]) < 5
                    or len(nbr[op[b, a]]) < 5):
                continue
            for _, u, v in olds:
                del op[a, u], op[u, v], op[v, a]
            for u in nbr.pop(a):
                nbr[u].discard(a)
            put(*news)

    def flip():
        for a, b in list(op):
            if (a, b) not in op:
                continue
            c, d = op[a, b], op[b, a]
            g = [len(nbr[v]) - 6 for v in (a, b, c, d)]
            if (g[0] + g[1] - g[2] - g[3] <= 2
                    or d in nbr[c]):
                continue
            olds = [(a, b, c), (b, a, d)]
            news = [(c, d, b), (d, c, a)]
            if (aligned(olds, news)
                    and worst(news)
                    > min(.15, worst(olds))):
                detach(a, b)
                put(*news)

    def relax():
        for v in list(nbr):
            E, x = list(star(v)), P[v]
            q, N = worst(E), [crossp(t) for t in E]
            n = sum(N) / np.linalg.norm(sum(N))
            d = sum(P[u] for u in nbr[v]) / len(nbr[v]) - x
            P[v] = project(x + d - (d @ n) * n)
            turns = any(m @ crossp(t) <= 0
                       for m, t in zip(N, E))
            if turns or worst(E) < min(q, .15):
                P[v] = x

    put(*np.asarray(T).tolist())
    for _ in range(rounds):
        for step in (subdivide, collapse, flip, relax):
            step()
    T = np.array([(a, b, c) for (a, b), c in op.items()
                  if a < b and a < c])
    u, i = np.unique(T, return_inverse=True)
    return np.array(P)[u], i.reshape(-1, 3)
