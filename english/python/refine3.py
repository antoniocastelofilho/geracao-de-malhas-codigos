from collections import deque
import math
from delaunay3 import Delaunay3, faces
from orient3 import total3


def sphere(a, b, c, d):
    """Center and radius of the sphere through four points."""
    M = [[x - y for x, y in zip(p, a)] for p in (b, c, d)]
    q = [sum(x * x for x in m) / 2 for m in M]
    D = total3(*M) or 1e-30           # almost coplanar
    v = [total3(*([*m[:k], q[i], *m[k+1:]]
                 for i, m in enumerate(M))) / D
         for k in range(3)]
    c = tuple(x + y for x, y in zip(a, v))
    return c, math.hypot(*v)


def root(f, p, q):
    """Point of the segment pq where f changes sign."""
    s = f(p) < 0
    for _ in range(40):
        m = tuple((x + y) / 2 for x, y in zip(p, q))
        p, q = (m, q) if (f(m) < 0) == s else (p, m)
    return m


def refine3(f, X, radius, hs, hv, B=2.0):
    """Mesh of the solid f < 0, contained in the ball of the
    given radius, from points X of the surface. hs:
    largest radius of the surface balls; hv: largest
    circumradius; B: largest ratio between circumradius
    and shortest edge."""
    D = Delaunay3(radius)
    E, S, scan, bads = {}, {}, deque(), deque()

    def insert(p, cav=None):
        cav = cav or D.cavity(p)
        for t in cav[0]:
            E.pop(frozenset(t), None)
            for g, _ in faces(t):
                S.pop(frozenset(g), None)
        news = D.insert(p, cav)
        for t in news:
            c, R = sphere(*(D.P[i] for i in t))
            E[frozenset(t)] = c, R, f(c) < 0
            l = min(math.dist(D.P[i], D.P[j])
                    for i in t for j in t if i < j)
            if f(c) < 0 and (R > B * l or R > hv):
                bads.append(t)
        for t in news:
            for g, _ in faces(t):
                v, k = D.neighbor(g), frozenset(g)
                if v is None:
                    continue
                c, _, a = E[frozenset(t)]
                d, _, b = E[frozenset(v)]
                if a != b:       # the dual crosses the surface
                    m = root(f, c, d)
                    S[k] = m, math.dist(m, D.P[g[0]])
                    if S[k][1] > hs:
                        scan.append((k, m))

    for x in X:
        insert(x)
    while scan or bads:
        if scan:                        # rule 1
            k, m = scan.popleft()
            if k in S and S[k][0] == m:
                insert(m)
            continue
        t = bads.popleft()              # rule 2
        if D.op.get(min(t[1:4], t[2:] + t[1:2],
                        t[3:] + t[1:3])) != t[0]:
            continue
        c = E[frozenset(t)][0]
        cav = D.cavity(c)
        G = {frozenset(g) for u in cav[0]
             for g, _ in faces(u)}
        ball = next((S[g] for g in G if g in S and
                     math.dist(c, S[g][0]) < S[g][1]), None)
        if ball:
            bads.append(t)
            insert(ball[0])
        else:
            insert(c, cav)
    T = [t for t in D.tets() if E[frozenset(t)][2]]
    return D.P, T, list(S)
