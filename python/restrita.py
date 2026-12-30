from delaunay import delaunay
from estrutura import troca
from lawson import lawson
from orient import orient


def cruza(P, a, b, c, d):
    """Os segmentos ab e cd se cruzam em um ponto interior
    a ambos?"""
    s = lambda i, j, k: orient(P[i], P[j], P[k])
    return (s(a, b, c) * s(a, b, d) < 0
            and s(c, d, a) * s(c, d, b) < 0)


def recupera(P, op, u, v):
    """Faz uv ser aresta da triangulação, por trocas de
    diagonal."""
    altura = lambda p: (orient(P[u], P[v], P[p]), P[p])
    X = {(p, q) for p, q in op
         if altura(p)[0] > 0 and cruza(P, u, v, p, q)}
    while X:
        p = max((p for p, _ in X), key=altura) # mais longe
        q = next(q for r, q in X if r == p and
                 cruza(P, p, q, op[p, q], op[q, p]))
        X.remove((p, q))
        c, d = troca(op, p, q)
        if cruza(P, u, v, c, d):
            X.add((c, d) if altura(c)[0] > 0 else (d, c))
    if (u, v) not in op and (v, u) not in op:
        raise ValueError(f"{u, v} passa por outro ponto")


def delaunay_restrita(P, S):
    """Triangulação de Delaunay de P com os segmentos S
    (pares de índices), que só se encontram em pontos de
    P."""
    op = delaunay(P)
    fixas = {frozenset(s) for s in S}
    for u, v in S:
        recupera(P, op, u, v)
    lawson(P, op, fixas)
    return op
