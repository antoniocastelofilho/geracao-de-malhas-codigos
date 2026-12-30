import math


def snap(P, T, f, alpha=0.25):
    """Mesh of {f < 0} from the background mesh P, T: takes
    the nearby vertices to the curve and cuts off the
    rest."""
    P, F, S, new = list(P), [f(p) for p in P], [], {}
    short, close = [math.inf] * len(P), {}
    E = {(min(e), max(e)) for a, b, c in T
         for e in ((a, b), (b, c), (c, a))}
    point = lambda a, b, t: tuple(
        (1 - t) * x + t * y for x, y in zip(P[a], P[b]))
    for a, b in E:
        for v in (a, b):
            short[v] = min(short[v], math.dist(P[a], P[b]))
    for a, b in E:
        if F[a] * F[b] < 0:
            c = point(a, b, F[a] / (F[a] - F[b]))
            for v in (a, b):
                d = math.dist(P[v], c)
                if d < min(alpha * short[v],
                           close.get(v, (math.inf,))[0]):
                    close[v] = d, c
    for v, (_, c) in close.items():              # snapping
        P[v], F[v] = c, 0.0

    def cutoff(a, b):
        a, b = min(a, b), max(a, b)
        if (a, b) not in new:
            new[a, b] = len(P)
            P.append(point(a, b, F[a] / (F[a] - F[b])))
        return new[a, b]

    for t in T:                                  # cutting
        r = []
        for a, b in zip(t, t[1:] + t[:1]):
            r += [a] * (F[a] <= 0)
            r += [cutoff(a, b)] if F[a] * F[b] < 0 else []
        if all(F[a] == 0 for a in t):
            m = [sum(P[a][k] for a in t) / 3
                 for k in (0, 1)]
            r = r if f(m) < 0 else []
        if len(r) == 4 and (math.dist(P[r[0]], P[r[2]]) >
                            math.dist(P[r[1]], P[r[3]])):
            r = r[1:] + r[:1]              # short diagonal
        if len(r) > 2 and any(F[a] <= 0 for a in t):
            S += [(r[0], r[k], r[k + 1])
                  for k in range(1, len(r) - 1)]
    used = sorted({a for t in S for a in t})
    name = {a: k for k, a in enumerate(used)}
    return ([P[a] for a in used],
            [tuple(name[a] for a in t) for t in S])
