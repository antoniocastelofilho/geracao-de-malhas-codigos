import math
import numpy as np


def remalha(P, T, h, projeta, voltas=8):
    """Refaz uma superfície fechada e lisa com lados
    próximos de h, por operações locais. projeta(x) leva um
    ponto de volta à superfície."""
    P = [np.array(p, float) for p in P]
    op, viz = {}, {}
    cruz = lambda t: np.cross(P[t[1]] - P[t[0]],
                              P[t[2]] - P[t[0]])
    lado = lambda a, b: math.dist(P[a], P[b])

    def poe(*Ts):
        for a, b, c in Ts:
            op[a, b], op[b, c], op[c, a] = c, a, b
            for u, v in ((a, b), (b, c), (c, a)):
                viz.setdefault(u, set()).add(v)
                viz.setdefault(v, set()).add(u)

    def solta(a, b):            # retira os dois vizinhos
        c, d = op[a, b], op[b, a]
        for e in ((a, b), (b, c), (c, a),
                  (b, a), (a, d), (d, b)):
            del op[e]
        viz[a].discard(b)
        viz[b].discard(a)
        return c, d

    def estrela(v):
        b = a = next(iter(viz[v]))
        while True:
            yield v, b, op[v, b]
            b = op[v, b]
            if b == a:
                return

    def alinhados(velhos, novos):
        """Os triângulos novos olham para o lado certo?"""
        n = sum(map(cruz, velhos))
        n /= np.linalg.norm(n)
        return all(n @ m > 0.5 * np.linalg.norm(m)
                   for m in map(cruz, novos))

    def pior(ts):
        return min(np.linalg.norm(cruz(t)) / sum(
            lado(t[k], t[k - 1])**2 for k in range(3))
            for t in ts)

    def divide():
        E = [(lado(*e), *e) for e in op if e[0] < e[1]]
        for l, a, b in sorted(E, reverse=True):
            if l <= 4 / 3 * h:
                break
            if (a, b) in op:
                m = len(P)
                P.append(projeta((P[a] + P[b]) / 2))
                c, d = solta(a, b)
                poe((a, m, c), (m, b, c),
                    (b, m, d), (m, a, d))

    def contrai():
        E = [(lado(*e), *e) for e in op]
        for l, a, b in sorted(E):
            if l >= 4 / 5 * h:
                break
            if ((a, b) not in op or viz[a] & viz[b]
                    != {op[a, b], op[b, a]}):
                continue
            velhos = list(estrela(a))
            novos = [(b, u, v) for _, u, v in velhos
                     if b not in (u, v)]
            if (max(lado(b, u) for u in viz[a]) > 4 / 3 * h
                    or not alinhados(velhos, novos)
                    or len(viz[op[a, b]]) < 5
                    or len(viz[op[b, a]]) < 5):
                continue
            for _, u, v in velhos:
                del op[a, u], op[u, v], op[v, a]
            for u in viz.pop(a):
                viz[u].discard(a)
            poe(*novos)

    def troca():
        for a, b in list(op):
            if (a, b) not in op:
                continue
            c, d = op[a, b], op[b, a]
            g = [len(viz[v]) - 6 for v in (a, b, c, d)]
            if (g[0] + g[1] - g[2] - g[3] <= 2
                    or d in viz[c]):
                continue
            velhos = [(a, b, c), (b, a, d)]
            novos = [(c, d, b), (d, c, a)]
            if (alinhados(velhos, novos)
                    and pior(novos)
                    > min(.15, pior(velhos))):
                solta(a, b)
                poe(*novos)

    def relaxa():
        for v in list(viz):
            E, x = list(estrela(v)), P[v]
            q, N = pior(E), [cruz(t) for t in E]
            n = sum(N) / np.linalg.norm(sum(N))
            d = sum(P[u] for u in viz[v]) / len(viz[v]) - x
            P[v] = projeta(x + d - (d @ n) * n)
            vira = any(m @ cruz(t) <= 0
                       for m, t in zip(N, E))
            if vira or pior(E) < min(q, .15):
                P[v] = x

    poe(*np.asarray(T).tolist())
    for _ in range(voltas):
        for passo in (divide, contrai, troca, relaxa):
            passo()
    T = np.array([(a, b, c) for (a, b), c in op.items()
                  if a < b and a < c])
    u, i = np.unique(T, return_inverse=True)
    return np.array(P)[u], i.reshape(-1, 3)
