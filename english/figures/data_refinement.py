"""Lake of the chapter on Delaunay refinement: contour of the water at elevation 60 in the valley of the
chapter on Delaunay triangulations, with an invented island."""
import numpy as np
from data_delaunay import elevation, axis, LEVEL

ISLAND = (1.36, .97, .13, .06, -.35)                    # center, semi-axes and inclination (km)

def shore(x, side):
    """Ordinate of the shore at the abscissa x, by bisection from the riverbed."""
    a, b = float(axis(x)), 2.0 if side > 0 else 0.0
    for _ in range(50):
        m = (a + b)/2
        if elevation([(x, m)])[0] < LEVEL: a = m
        else: b = m
    return a

def lake(n=30, k=12):
    """Points and segments of the contour, with the water on the left: shores with n+1 points and island with
    k."""
    x = np.linspace(.42, 3.55, n+1)
    P = [(float(s), shore(s, -1)) for s in x] + [(float(s), shore(s, 1)) for s in x[::-1]]
    m = len(P); S = [(i, (i+1) % m) for i in range(m)]
    c, d, a, b, th = ISLAND; t = -np.arange(k)*2*np.pi/k
    u, v = a*np.cos(t), b*np.sin(t)
    P += [(float(p), float(q)) for p, q in zip(c + u*np.cos(th) - v*np.sin(th), d + u*np.sin(th) + v*np.cos(th))]
    S += [(m+i, m+(i+1) % k) for i in range(k)]
    return P, S
