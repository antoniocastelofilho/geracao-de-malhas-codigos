from circuncentro import circuncentro
from delaunay import delaunay


def crosta(P):
    """Reconstrução de curvas pela crosta: arestas entre
    pontos de P na triangulação de Delaunay de P e dos
    seus vértices de Voronoi."""
    P = [tuple(map(float, p)) for p in P]
    V = {circuncentro(P[a], P[b], P[c])
         for (a, b), c in delaunay(P).items()
         if a < min(b, c)}
    op = delaunay(P + sorted(V - set(P)), True)
    n = len(P)
    return sorted({(min(e), max(e)) for e in op
                   if min(e) >= 0 and max(e) < n})
