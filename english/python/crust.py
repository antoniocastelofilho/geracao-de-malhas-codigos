from circumcenter import circumcenter
from delaunay import delaunay


def crust(P):
    """Curve reconstruction by the crust: edges between
    points of P in the Delaunay triangulation of P and
    its Voronoi vertices."""
    P = [tuple(map(float, p)) for p in P]
    V = {circumcenter(P[a], P[b], P[c])
         for (a, b), c in delaunay(P).items()
         if a < min(b, c)}
    op = delaunay(P + sorted(V - set(P)), True)
    n = len(P)
    return sorted({(min(e), max(e)) for e in op
                   if min(e) >= 0 and max(e) < n})
