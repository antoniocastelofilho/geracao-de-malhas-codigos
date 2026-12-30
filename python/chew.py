import math
from circuncentro import centro, circuncentro, dentro
from estrutura import triangulos
from restrita import delaunay_restrita


def reparte(P, S, h):
    """Divide cada segmento em partes iguais, de
    comprimento entre h e raiz(3) h."""
    P, R = list(P), []
    for a, b in S:
        L = math.dist(P[a], P[b])
        k = max(1, math.ceil(L / (math.sqrt(3) * h) - 1e-9))
        if L / k < h * (1 - 1e-9):
            raise ValueError(f"h não serve para {a, b}")
        ind = [a, *range(len(P), len(P) + k - 1), b]
        P += [tuple(P[a][m] + i / k * (P[b][m] - P[a][m])
                    for m in (0, 1)) for i in range(1, k)]
        R += zip(ind, ind[1:])
    return P, R


def chew(P, S, h):
    """Primeiro algoritmo de Chew no domínio limitado por
    S. Os segmentos medem de h a raiz(3) h, e os pontos
    distam ao menos h. Em cada rodada, insere os
    circuncentros dos triângulos com raio maior que h que
    distam h dos já escolhidos."""
    P = [tuple(map(float, p)) for p in P]
    contorno = [(P[a], P[b]) for a, b in S]
    while True:
        op = delaunay_restrita(P, S)
        T = [t for t in triangulos(op).tolist()
             if dentro(centro(P, t), contorno)]
        N = []
        for t in T:
            c = circuncentro(*(P[i] for i in t))
            if (math.dist(c, P[t[0]]) > h * (1 + 1e-9)
                and all(math.dist(c, q) >= h for q in N)):
                N.append(c)
        if not N:
            return P, T
        P += N
