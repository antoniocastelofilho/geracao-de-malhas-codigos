from estrutura import troca
from no_circulo import no_circulo


def lawson(P, op, fixas=()):
    """Troca diagonais até que toda aresta interna, fora
    as fixas, seja localmente de Delaunay. Altera op e
    devolve o número de trocas."""
    pilha = [e for e in op if e[0] < e[1]]
    trocas = 0
    while pilha:
        a, b = pilha.pop()
        if ((a, b) not in op or (b, a) not in op
                or frozenset((a, b)) in fixas):
            continue
        c, d = op[a, b], op[b, a]
        if no_circulo(P[a], P[b], P[c], P[d]) > 0:
            troca(op, a, b)
            pilha += [(a, d), (d, b), (b, c), (c, a)]
            trocas += 1
    return trocas
