import math
import numpy as np


def remalha2(P, T, metrica, voltas=10):
    """Refaz uma malha plana para que os lados meçam 1 na
    métrica: metrica(x) devolve uma matriz 2 x 2. O contorno
    é poligonal, e as suas quinas não se movem."""
    P = [np.array(p, float) for p in P]
    M = [metrica(p) for p in P]
    op, viz = {}, {}

    def lado(a, b):
        u = P[b] - P[a]
        return math.sqrt(u @ (M[a] + M[b]) @ u / 2)

    def nota(t):
        """Qualidade do triângulo t na métrica média."""
        a, b, c = t
        N = (M[a] + M[b] + M[c]) / 3
        u, v = P[b] - P[a], P[c] - P[a]
        w = v - u
        A = u[0] * v[1] - u[1] * v[0]
        return 2 * math.sqrt(3 * np.linalg.det(N)) * A / (
            u @ N @ u + v @ N @ v + w @ N @ w)

    def poe(*Ts):
        for a, b, c in Ts:
            op[a, b], op[b, c], op[c, a] = c, a, b
            for u, v in ((a, b), (b, c), (c, a)):
                viz.setdefault(u, set()).add(v)
                viz.setdefault(v, set()).add(u)

    def tira(a, b):
        """Retira o triângulo à esquerda de ab."""
        c = op[a, b]
        for u, v in ((a, b), (b, c), (c, a)):
            del op[u, v]
            if (v, u) not in op:
                viz[u].discard(v)
                viz[v].discard(u)
        return c

    def estrela(v):
        return [(v, b, op[v, b]) for b in list(viz[v])
                if (v, b) in op]

    def borda(v):
        return [u for u in viz[v]
                if ((u, v) in op) != ((v, u) in op)]

    def quina(v):
        b = borda(v)
        if len(b) != 2:
            return bool(b)
        u, w = P[b[0]] - P[v], P[b[1]] - P[v]
        A = u[0] * w[1] - u[1] * w[0]
        return u @ w >= 0 or abs(A) > 1e-9 * abs(u @ w)

    def divide():
        E = [(lado(*e), *e) for e in op
             if e[0] < e[1] or e[::-1] not in op]
        for l, a, b in sorted(E, reverse=True):
            if l <= 4 / 3:
                break
            if (a, b) not in op:
                continue
            m = len(P)
            P.append((P[a] + P[b]) / 2)
            M.append(metrica(P[m]))
            for u, v in ((a, b), (b, a)):
                if (u, v) in op:
                    c = tira(u, v)
                    poe((u, m, c), (m, v, c))

    def contrai():
        E = [(lado(*e), *e) for e in op]
        E += [(l, b, a) for l, a, b in E
              if (b, a) not in op]
        for l, a, b in sorted(E):
            if l >= 0.7:
                break
            if a not in viz or b not in viz[a]:
                continue
            fora = ((a, b) in op) != ((b, a) in op)
            if quina(a) or borda(a) and not fora:
                continue
            if len(viz[a] & viz[b]) != 2 - fora:
                continue
            velhos = estrela(a)
            novos = [(b, u, v) for _, u, v in velhos
                     if b not in (u, v)]
            pior = min(.3, *map(nota, velhos))
            if (not novos or min(map(nota, novos)) <= pior
                    or max(lado(b, u) for u in viz[a])
                    > 1.4):
                continue
            for _, u, v in velhos:
                tira(a, u)
            del viz[a]
            poe(*novos)

    def troca():
        for a, b in list(op):
            if (a, b) not in op or (b, a) not in op:
                continue
            c, d = op[a, b], op[b, a]
            novos = [(c, d, b), (d, c, a)]
            pior = min(nota((a, b, c)), nota((b, a, d)))
            if (d not in viz[c] and
                    lado(c, d) < max(4 / 3, lado(a, b)) and
                    min(map(nota, novos)) > pior + 1e-9):
                tira(a, b)
                tira(b, a)
                poe(*novos)

    def relaxa():
        for v in list(viz):
            if borda(v):
                continue
            E, x, N = estrela(v), P[v], M[v]
            q = min(map(nota, E))
            w = [(lado(v, u), P[u]) for u in viz[v]]
            y = sum(l * p for l, p in w) / sum(
                l for l, _ in w)
            P[v] = (x + y) / 2
            M[v] = metrica(P[v])
            if min(map(nota, E)) < q:
                P[v], M[v] = x, N

    poe(*np.asarray(T).tolist())
    for _ in range(voltas):
        for passo in (divide, contrai, troca, relaxa):
            passo()
    T = np.array([(a, b, c) for (a, b), c in op.items()
                  if a < b and a < c])
    u, i = np.unique(T, return_inverse=True)
    return np.array(P)[u], i.reshape(-1, 3)
