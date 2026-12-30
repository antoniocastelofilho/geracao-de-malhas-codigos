import math


def circumcenter(a, b, c):
    """Center of the circle through a, b, c."""
    u, v = b[0]-a[0], b[1]-a[1]
    z, w = c[0]-a[0], c[1]-a[1]
    p, q, d = u*u + v*v, z*z + w*w, 2 * (u*w - v*z)
    return a[0] + (w*p - v*q) / d, a[1] + (u*q - z*p) / d


def inside(p, contour):
    """Is the point p in the region bounded by the given
    segments? Counts the crossings with the half-line
    that leaves to the right."""
    n = 0
    for (a, b), (c, d) in contour:
        if (b > p[1]) != (d > p[1]):
            n += p[0] < a + (p[1] - b) * (c - a) / (d - b)
    return n % 2 == 1


def center(P, t):
    """Centroid of the triangle t."""
    return tuple(math.fsum(P[i][m] for i in t) / 3
                 for m in (0, 1))
