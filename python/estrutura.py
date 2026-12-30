import numpy as np


def opostos(T):
    """Dicionário que leva cada aresta orientada (a, b) ao
    terceiro vértice do triângulo que está à sua
    esquerda."""
    op = {}
    for a, b, c in np.asarray(T).tolist():
        op[a, b], op[b, c], op[c, a] = c, a, b
    return op


def triangulos(op):
    """Lista de triângulos guardada em um dicionário de
    opostos."""
    return np.array(sorted(
        (a, b, c) for (a, b), c in op.items()
        if 0 <= a < b and a < c))


def troca(op, a, b):
    """Troca a diagonal ab do quadrilátero a, d, b, c por
    cd."""
    c, d = op.pop((a, b)), op.pop((b, a))
    op[c, d], op[d, b], op[b, c] = b, c, d
    op[d, c], op[c, a], op[a, d] = a, d, c
    return c, d
