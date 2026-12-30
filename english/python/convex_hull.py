from orient import orient


def chain(P, order):
    """Part of the convex hull that is traversed with P in
    the given order."""
    s = []
    for i in order:
        while (len(s) > 1 and
               orient(P[s[-2]], P[s[-1]], P[i]) <= 0):
            s.pop()
        s.append(i)
    return s[:-1]


def convex_hull(P):
    """Vertices of the convex hull of P, counterclockwise."""
    order = sorted(range(len(P)), key=lambda i: P[i])
    return chain(P, order) + chain(P, order[::-1])
