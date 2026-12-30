from no_circulo import no_circulo
from orient import orient


def conflito(P, a, b, c, p):
    """O círculo do triângulo abc contém p? O vértice -1
    está no infinito, e o seu círculo é um semiplano."""
    while -1 in (a, b):
        a, b, c = b, c, a
    A, B = P[a], P[b]
    if c >= 0:
        return no_circulo(A, B, P[c], p) > 0
    s = orient(A, B, p)
    g = sum((A[k]-p[k]) * (B[k]-p[k]) for k in (0, 1))
    return s > 0 or s == 0 and g < 0


def localiza(P, op, t, p):
    """Caminha do triângulo t ao triângulo que contém
    p."""
    while True:
        for a, b in (t[:2], t[1:], (t[2], t[0])):
            if orient(P[a], P[b], p) < 0:
                t = (b, a, op[b, a])
                break
        else:
            return t
        if t[2] < 0:
            return t


def insere(P, op, i, t):
    """Insere o ponto P[i], com a caminhada a partir de t.
    Devolve um triângulo novo e o número de triângulos
    criados."""
    a, b, c = localiza(P, op, t, P[i])
    pilha, borda = [(a, b), (b, c), (c, a)], []
    for e in pilha:
        del op[e]
    while pilha:                      # escava a cavidade
        u, v = pilha.pop()
        w = op.get((v, u))
        if w is None:
            continue
        if conflito(P, v, u, w, P[i]):
            del op[v, u], op[u, w], op[w, v]
            pilha += [(u, w), (w, v)]
        else:
            borda.append((u, v))
    for u, v in borda:                # liga P[i] à borda
        op[u, v], op[v, i], op[i, u] = i, u, v
        if u >= 0 and v >= 0:
            t = (u, v, i)
    return t, len(borda)


def delaunay(P, infinito=False):
    """Triangulação de Delaunay dos pontos P, inseridos na
    ordem dada. Devolve o dicionário de opostos, com os
    triângulos do infinito se isso for pedido."""
    k = next(k for k in range(2, len(P))
             if orient(P[0], P[1], P[k]))
    s = orient(P[0], P[1], P[k])
    a, b, c = t = (0, 1, k) if s > 0 else (1, 0, k)
    op = {(a, b): c, (b, c): a, (c, a): b}
    for u, v in ((b, a), (c, b), (a, c)):
        op[u, v], op[v, -1], op[-1, u] = -1, u, v
    for i in range(2, len(P)):
        if i != k:
            t, _ = insere(P, op, i, t)
    return op if infinito else {e: c for e, c in op.items()
                                if min(*e, c) >= 0}
