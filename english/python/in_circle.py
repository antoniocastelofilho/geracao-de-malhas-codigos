from fractions import Fraction


def in_circle(a, b, c, d):
    """Positive if d is inside the circle through a, b, c,
    taken counterclockwise, zero if it is on the circle.
    Exact sign."""
    def total(p, q, r, s, sgn):
        (x, y), (u, v), (z, w) = ((t[0]-s[0], t[1]-s[1])
                                  for t in (p, q, r))
        m = abs if sgn else (lambda t: t)
        g = 1 if sgn else -1
        return ((x*x + y*y) * (m(u*w) + g * m(v*z))
                + (u*u + v*v) * (m(z*y) + g * m(w*x))
                + (z*z + w*w) * (m(x*v) + g * m(y*u)))
    D = total(a, b, c, d, False)
    if abs(D) > 2e-15 * total(a, b, c, d, True):
        return D
    F = [[Fraction(t) for t in p] for p in (a, b, c, d)]
    D = total(*F, False)
    return (D > 0) - (D < 0)
