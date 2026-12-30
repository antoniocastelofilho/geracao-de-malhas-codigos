from fractions import Fraction


def orient(a, b, c):
    """Positive if a, b, c are counterclockwise, zero if
    they are on a line. The sign is exact."""
    e = (b[0] - a[0]) * (c[1] - a[1])
    f = (b[1] - a[1]) * (c[0] - a[0])
    if abs(e - f) > 4e-16 * (abs(e) + abs(f)):
        return e - f
    a, b, c = ([Fraction(t) for t in p] for p in (a, b, c))
    d = ((b[0]-a[0]) * (c[1]-a[1])
         - (b[1]-a[1]) * (c[0]-a[0]))
    return (d > 0) - (d < 0)
