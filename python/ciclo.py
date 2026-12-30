import math
import numpy as np
from lawson import lawson
from molas import altura
from move import move


def menor(a, b, c):
    """Menor ângulo do triângulo, em graus."""
    def ang(p, q, r):
        u = q[0] - p[0], q[1] - p[1]
        w = r[0] - p[0], r[1] - p[1]
        return math.atan2(u[0] * w[1] - u[1] * w[0],
                          u[0] * w[0] + u[1] * w[1])
    return math.degrees(min(ang(a, b, c), ang(b, c, a),
                            ang(c, a, b)))


def suaviza(P, op, livres):
    """Leva cada vértice livre à média dos vizinhos, se isso
    aumenta o menor ângulo em volta dele."""
    elo = {}
    for (a, b), c in op.items():
        elo.setdefault(c, []).append((a, b))
    for i in livres:
        nota = lambda p: min(menor(P[a], P[b], p)
                             for a, b in elo[i])
        n = len(elo[i])
        m = tuple(sum(P[a][k] for a, _ in elo[i]) / n
                  for k in (0, 1))
        if nota(m) > nota(P[i]):
            P[i] = m


def ciclo(P, T, S, alvo, passos, voltas=3):
    """Movimento grande: em cada passo, move a malha, troca
    diagonais e suaviza. S: segmentos fixos do contorno."""
    F = np.unique(np.asarray(S))
    livres = sorted(set(range(len(P))) - set(F.tolist()))
    fixas = {frozenset(s) for s in np.asarray(S).tolist()}
    for k in range(passos):
        meta = lambda s: alvo((k + s) / passos)
        P, s = move(P, T, F, meta, altura, passo=1.0)
        if s < 1:
            raise ValueError(f"a malha travou no passo {k}")
        op = {(t[i], t[i - 2]): t[i - 1]
              for t in T.tolist() for i in range(3)}
        Q = [tuple(p) for p in P.tolist()]
        for _ in range(voltas):
            lawson(Q, op, fixas)
            suaviza(Q, op, livres)
        P = np.array(Q)
        T = np.array([(a, b, c) for (a, b), c in op.items()
                      if a < b and a < c])
    return P, T
