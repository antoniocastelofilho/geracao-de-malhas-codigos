from collections import deque
import math
from circumcenter import center, circumcenter, inside
from delaunay import delaunay, insert


def ruppert(P, S, angle=20.0, h=None, limit=10**5):
    """Ruppert's algorithm in the domain bounded by S, whose
    segments meet at angles of at least 60 degrees. h(x):
    largest radius allowed at x. Stops if there are more
    than limit points. Returns the points, the triangles
    and the subsegments."""
    P = [tuple(map(float, p)) for p in P]
    contour = [(P[a], P[b]) for a, b in S]
    B = 1 / (2 * math.sin(math.radians(angle)))
    op, segs = delaunay(P, True), {tuple(s) for s in S}
    t0 = next((a, b, c) for (a, b), c in op.items()
              if min(a, b, c) >= 0)
    triang = deque((a, b, c) for (a, b), c in op.items()
                   if a < b and a < c)
    scan = list(segs)       # subsegments to examine

    def encroaches(p, a, b):
        (x, y), (z, w) = P[a], P[b]
        u, v = p
        return (x-u) * (z-u) + (y-v) * (w-v) <= 0

    def encroached(a, b):
        return any(e not in op or
                   op[e] >= 0 and encroaches(P[op[e]], a, b)
                   for e in ((a, b), (b, a)))

    def append_pt(p):
        nonlocal t0
        P.append(p)
        i = len(P) - 1
        t0, _ = insert(P, op, i, t0)
        a = b = t0[0] if t0[2] == i else t0[1]
        while True:          # triangles around i
            c = op[i, b]
            triang.append((i, b, c))
            for s in ((b, c), (c, b)):
                if s in segs:
                    scan.append(s)
            b = c
            if b == a:
                return i

    def subdivide(s):
        a, b = s
        segs.remove(s)
        m = len(P)
        segs.update([(a, m), (m, b)])
        (x, y), (z, w) = P[a], P[b]
        append_pt(((x + z) / 2, (y + w) / 2))
        scan.extend([(a, m), (m, b)])

    while (scan or triang) and len(P) < limit:
        if scan:                            # rule 1
            s = scan.pop()
            if s in segs and encroached(*s):
                subdivide(s)
            continue
        t = a, b, c = triang.popleft()       # rule 2
        if min(t) < 0 or op.get((a, b)) != c:
            continue
        if not inside(center(P, t), contour):
            continue
        o = circumcenter(P[a], P[b], P[c])
        R = math.dist(o, P[a])
        l = min(math.dist(P[i], P[j])
                for i, j in ((a, b), (b, c), (c, a)))
        if (R <= B * l and
                (h is None or R <= h(center(P, t)))):
            continue
        target = [s for s in segs if encroaches(o, *s)]
        for s in target:
            if s in segs:
                subdivide(s)
        if target:
            triang.append(t)
        else:
            append_pt(o)
    T = [(a, b, c) for (a, b), c in op.items()
         if 0 <= a < b and a < c
         and inside(center(P, (a, b, c)), contour)]
    return P, T, sorted(segs)
