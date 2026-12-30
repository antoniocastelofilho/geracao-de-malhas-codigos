from in_circle import in_circle
from orient import orient


def conflict(P, a, b, c, p):
    """Does the circle of the triangle abc contain p? The
    vertex -1 is at infinity, and its circle is a
    half-plane."""
    while -1 in (a, b):
        a, b, c = b, c, a
    A, B = P[a], P[b]
    if c >= 0:
        return in_circle(A, B, P[c], p) > 0
    s = orient(A, B, p)
    g = sum((A[k]-p[k]) * (B[k]-p[k]) for k in (0, 1))
    return s > 0 or s == 0 and g < 0


def locate(P, op, t, p):
    """Walks from the triangle t to the triangle that
    contains p."""
    while True:
        for a, b in (t[:2], t[1:], (t[2], t[0])):
            if orient(P[a], P[b], p) < 0:
                t = (b, a, op[b, a])
                break
        else:
            return t
        if t[2] < 0:
            return t


def insert(P, op, i, t):
    """Inserts the point P[i], with the walk starting at t.
    Returns a new triangle and the number of triangles
    created."""
    a, b, c = locate(P, op, t, P[i])
    stack, rim = [(a, b), (b, c), (c, a)], []
    for e in stack:
        del op[e]
    while stack:                      # digs the cavity
        u, v = stack.pop()
        w = op.get((v, u))
        if w is None:
            continue
        if conflict(P, v, u, w, P[i]):
            del op[v, u], op[u, w], op[w, v]
            stack += [(u, w), (w, v)]
        else:
            rim.append((u, v))
    for u, v in rim:                # connects P[i] to the rim
        op[u, v], op[v, i], op[i, u] = i, u, v
        if u >= 0 and v >= 0:
            t = (u, v, i)
    return t, len(rim)


def delaunay(P, infinity=False):
    """Delaunay triangulation of the points P, inserted in
    the given order. Returns the dictionary of opposites,
    with the triangles at infinity if asked."""
    k = next(k for k in range(2, len(P))
             if orient(P[0], P[1], P[k]))
    s = orient(P[0], P[1], P[k])
    a, b, c = t = (0, 1, k) if s > 0 else (1, 0, k)
    op = {(a, b): c, (b, c): a, (c, a): b}
    for u, v in ((b, a), (c, b), (a, c)):
        op[u, v], op[v, -1], op[-1, u] = -1, u, v
    for i in range(2, len(P)):
        if i != k:
            t, _ = insert(P, op, i, t)
    return op if infinity else {e: c for e, c in op.items()
                                if min(*e, c) >= 0}
