import heapq
import math
from grid import Grid
from orient import orient


def intersect(p, q, u, v):
    """Do the closed segments pq and uv have a common point?"""
    s = [orient(p, q, u), orient(p, q, v),
         orient(u, v, p), orient(u, v, q)]
    if s[0] * s[1] < 0 and s[2] * s[3] < 0:
        return True
    cases = zip(s, (p, p, u, u), (q, q, v, v), (u, v, p, q))
    return any(o == 0 and min(a, b) <= c <= max(a, b)
               for o, a, b, c in cases)


def fits(P, F, a, b, p, i):
    """Does the triangle P[a], P[b], p miss the edges F of
    the front, except at common vertices? i: index of p
    or -1."""
    A, B = P[a], P[b]
    if orient(A, B, p) <= 0:
        return False
    sides = (A, B), (B, p), (p, A)
    for u, v in F:
        U, V = P[u], P[v]
        if u not in (a, b, i) and all(
                orient(*l, U) >= 0 for l in sides):
            return False
        for c, C in ((a, A), (b, B)):
            if not {c, i} & {u, v} and intersect(C, p, U, V):
                return False
    return True


def distance(p, a, b):
    """Distance from the point p to the segment ab."""
    x, y = b[0] - a[0], b[1] - a[1]
    t = ((p[0]-a[0]) * x + (p[1]-a[1]) * y) / (x*x + y*y)
    t = min(1, max(0, t))
    return math.dist(p, (a[0] + t*x, a[1] + t*y))


def quality(a, b, c):
    """1 for the equilateral triangle, 0 for the degenerate
    one."""
    (x, y), (z, w) = (
        (p[0] - a[0], p[1] - a[1]) for p in (b, c))
    D = x*w - y*z
    s = x*x + y*y + z*z + w*w + (z-x)**2 + (w-y)**2
    return 2 * math.sqrt(3) * D / s


def ideal(a, b, h):
    """Ideal size and ideal point for the edge ab of the
    front."""
    l = math.dist(a, b)
    d = min(max(h, 0.6 * l), 2 * l)
    t = math.sqrt(d*d - l*l / 4) / l
    return d, ((a[0] + b[0]) / 2 - t * (b[1] - a[1]),
               (a[1] + b[1]) / 2 + t * (b[0] - a[0]))


def advance(P, S, h):
    """Mesh of the region on the left of the segments S,
    which are not split. h(x): desired size at x."""
    P, T, queue = [tuple(map(float, p)) for p in P], [], []
    total = sum(math.dist(P[a], P[b]) for a, b in S)
    F = Grid(total / len(S))

    def put(a, b):
        F.put((a, b), P[a], P[b])
        heapq.heappush(queue, (math.dist(P[a], P[b]), a, b))

    for a, b in S:
        put(a, b)
    while queue:
        _, a, b = heapq.heappop(queue)
        if (a, b) not in F.entries:
            continue
        A, B = P[a], P[b]
        q = lambda i: -quality(A, B, P[i])
        m = (A[0]+B[0]) / 2, (A[1]+B[1]) / 2
        d, c = ideal(A, B, h(m))
        corners = [(c[0]-d, c[1]-d), (c[0]+d, c[1]+d)]
        nbr = F.close(A, B, *corners)
        cand = {u for u, _ in nbr
                if math.dist(P[u], c) < 0.8 * d}
        k = next((i for i in sorted(cand - {a, b}, key=q)
                  if fits(P, nbr, a, b, P[i], i)), None)
        if (k is None and fits(P, nbr, a, b, c, -1) and
                all(distance(c, P[u], P[v]) >= d / 2
                    for u, v in nbr)):
            k = len(P)
            P.append(c)
        if k is None:                # rule (A4)
            every = {u for u, _ in F.entries} - {a, b}
            k = next(i for i in sorted(every, key=q)
                     if fits(P, F.close(A, B, P[i]),
                              a, b, P[i], i))
        T.append((a, b, k))
        F.remove((a, b))
        for u, v in ((a, k), (k, b)):
            if (v, u) in F.entries:
                F.remove((v, u))
            else:
                put(u, v)
    return P, T
