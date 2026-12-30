from fractions import Fraction


def total3(a, b, c, sgn=True):
    """Determinant with rows a, b, c, or the sum of the
    absolute values of its terms."""
    if not sgn:
        a, b, c = ([abs(x) for x in v] for v in (a, b, c))
    g = -1 if sgn else 1
    return (a[0] * (b[1] * c[2] + g * b[2] * c[1])
            + a[1] * (b[2] * c[0] + g * b[0] * c[2])
            + a[2] * (b[0] * c[1] + g * b[1] * c[0]))


def orient3(a, b, c, d):
    """Determinant of b - a, c - a, d - a: six times the
    volume, with exact sign."""
    M = [[x - y for x, y in zip(p, a)] for p in (b, c, d)]
    v = total3(*M)
    if abs(v) > 2e-15 * total3(*M, False):
        return v
    a, b, c, d = ([Fraction(t) for t in p]
                  for p in (a, b, c, d))
    v = total3(*([x - y for x, y in zip(p, a)]
                for p in (b, c, d)))
    return (v > 0) - (v < 0)


def on_sphere(a, b, c, d, e):
    """Positive if e is inside the sphere through a, b, c,
    d, with orient3(a, b, c, d) > 0. The sign is exact."""
    def total(P, e, sgn=True):
        M = [[x - y for x, y in zip(p, e)] for p in P]
        s = 0
        for k, m in enumerate(M):
            t = total3(*(M[:k] + M[k+1:]), sgn)
            g = -1 if sgn and k % 2 else 1
            s += g * sum(x * x for x in m) * t
        return s
    P = (a, b, c, d)
    D = total(P, e)
    if abs(D) > 1e-14 * total(P, e, False):
        return D
    P = [[Fraction(t) for t in p] for p in P]
    D = total(P, [Fraction(t) for t in e])
    return (D > 0) - (D < 0)
