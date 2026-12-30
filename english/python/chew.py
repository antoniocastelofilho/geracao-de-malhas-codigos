import math
from circumcenter import center, circumcenter, inside
from structure import triangles
from constrained import constrained_delaunay


def share(P, S, h):
    """Splits each segment into equal parts, of length
    between h and sqrt(3) h."""
    P, R = list(P), []
    for a, b in S:
        L = math.dist(P[a], P[b])
        k = max(1, math.ceil(L / (math.sqrt(3) * h) - 1e-9))
        if L / k < h * (1 - 1e-9):
            raise ValueError(f"h does not work for {a, b}")
        ind = [a, *range(len(P), len(P) + k - 1), b]
        P += [tuple(P[a][m] + i / k * (P[b][m] - P[a][m])
                    for m in (0, 1)) for i in range(1, k)]
        R += zip(ind, ind[1:])
    return P, R


def chew(P, S, h):
    """Chew's first algorithm in the domain bounded by S.
    The segments measure from h to sqrt(3) h, and the
    points are at least h apart. In each round, inserts
    the circumcenters of the triangles with radius larger
    than h that are at least h away from the ones already
    chosen."""
    P = [tuple(map(float, p)) for p in P]
    contour = [(P[a], P[b]) for a, b in S]
    while True:
        op = constrained_delaunay(P, S)
        T = [t for t in triangles(op).tolist()
             if inside(center(P, t), contour)]
        N = []
        for t in T:
            c = circumcenter(*(P[i] for i in t))
            if (math.dist(c, P[t[0]]) > h * (1 + 1e-9)
                and all(math.dist(c, q) >= h for q in N)):
                N.append(c)
        if not N:
            return P, T
        P += N
