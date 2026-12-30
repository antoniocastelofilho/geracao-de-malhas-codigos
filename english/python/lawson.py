from structure import flip
from in_circle import in_circle


def lawson(P, op, locked=()):
    """Flips diagonals until every interior edge, except the
    locked ones, is locally Delaunay. Changes op and
    returns the number of flips."""
    stack = [e for e in op if e[0] < e[1]]
    flips = 0
    while stack:
        a, b = stack.pop()
        if ((a, b) not in op or (b, a) not in op
                or frozenset((a, b)) in locked):
            continue
        c, d = op[a, b], op[b, a]
        if in_circle(P[a], P[b], P[c], P[d]) > 0:
            flip(op, a, b)
            stack += [(a, d), (d, b), (b, c), (c, a)]
            flips += 1
    return flips
