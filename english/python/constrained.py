from delaunay import delaunay
from structure import flip
from lawson import lawson
from orient import orient


def crosses(P, a, b, c, d):
    """Do the segments ab and cd cross at a point interior
    to both?"""
    s = lambda i, j, k: orient(P[i], P[j], P[k])
    return (s(a, b, c) * s(a, b, d) < 0
            and s(c, d, a) * s(c, d, b) < 0)


def recover(P, op, u, v):
    """Makes uv an edge of the triangulation, by flipping
    diagonals."""
    height = lambda p: (orient(P[u], P[v], P[p]), P[p])
    X = {(p, q) for p, q in op
         if height(p)[0] > 0 and crosses(P, u, v, p, q)}
    while X:
        p = max((p for p, _ in X), key=height) # farther
        q = next(q for r, q in X if r == p and
                 crosses(P, p, q, op[p, q], op[q, p]))
        X.remove((p, q))
        c, d = flip(op, p, q)
        if crosses(P, u, v, c, d):
            X.add((c, d) if height(c)[0] > 0 else (d, c))
    if (u, v) not in op and (v, u) not in op:
        raise ValueError(f"{u, v} passes through another point")


def constrained_delaunay(P, S):
    """Delaunay triangulation of P with the segments S
    (pairs of indices), which only meet at points of P."""
    op = delaunay(P)
    locked = {frozenset(s) for s in S}
    for u, v in S:
        recover(P, op, u, v)
    lawson(P, op, locked)
    return op
