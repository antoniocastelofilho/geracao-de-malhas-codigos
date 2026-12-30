import numpy as np


def prisma(a, b):
    """Três tetraedros do prisma de bases a e b. A
    diagonal de cada face lateral sai do seu vértice de
    menor índice."""
    v = [*a, *b]
    k = v.index(min(v))
    if k >= 3:
        a, b, k = b, a, k - 3
    a, b = [*a[k:], *a[:k]], [*b[k:], *b[:k]]
    T = [(a[0], b[0], b[1], b[2])]
    if min(a[1], b[2]) < min(a[2], b[1]):
        return T + [(a[0], a[1], b[1], b[2]),
                    (a[0], a[1], a[2], b[2])]
    return T + [(a[0], a[1], b[1], a[2]),
                (a[0], a[2], b[1], b[2])]


def orienta(P, T):
    """Troca dois vértices dos tetraedros de volume
    negativo."""
    a, b, c, d = (P[T[:, k]] for k in range(4))
    v = np.sum(np.cross(b - a, c - a) * (d - a), axis=1)
    T[v < 0] = T[v < 0][:, [0, 1, 3, 2]]
    return T


def recheio(f, P, T, alfa=0.25):
    """Tetraedros de {f < 0} a partir de uma malha de
    fundo: leva à superfície os vértices próximos e corta
    o resto."""
    P, F = np.array(P, float), f(np.asarray(P))
    T = np.asarray(T)
    T = T[F[T].min(axis=1) < 0]
    E = np.vstack([T[:, [i, j]] for i in range(4)
                   for j in range(i)])
    E = np.unique(np.sort(E, axis=1), axis=0)
    l = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    curto = np.full(len(P), np.inf)
    for k in (0, 1):
        np.minimum.at(curto, E[:, k], l)
    corte = lambda u, v: P[u] + (
        F[u] / (F[u] - F[v]) * (P[v] - P[u]))
    perto = {}
    for u, v in E[F[E[:, 0]] * F[E[:, 1]] < 0].tolist():
        c = corte(u, v)
        for x in (u, v):
            d = np.linalg.norm(c - P[x])
            if d < min(alfa * curto[x],
                       perto.get(x, (np.inf,))[0]):
                perto[x] = d, c
    for x, (_, c) in perto.items():      # ajuste
        P[x], F[x] = c, 0.0
    Q, novo, S = list(P), {}, []

    def c(u, v):
        k = min(u, v), max(u, v)
        if k not in novo:
            novo[k] = len(Q)
            Q.append(corte(*k))
        return novo[k]

    for t in T.tolist():                 # recorte
        n = [v for v in t if F[v] < 0]
        z = [v for v in t if F[v] == 0]
        p = [v for v in t if F[v] > 0]
        if n and not p:
            S.append(t)
        elif len(n) == 1:
            S.append([*n, *z, *(c(n[0], v) for v in p)])
        elif len(n) == 3:
            S += prisma(n, [c(v, p[0]) for v in n])
        elif len(n) == 2 and len(p) == 2:
            S += prisma(*([u, c(u, p[0]), c(u, p[1])]
                          for u in n))
        elif len(n) == 2:                # pirâmide
            q = [*n, c(n[1], p[0]), c(n[0], p[0])]
            k = q.index(min(q))
            q = q[k:] + q[:k]
            S += [(*z, *q[:3]), (*z, q[0], *q[2:])]
    usados, S = np.unique(S, return_inverse=True)
    Q = np.array(Q)[usados]
    return Q, orienta(Q, S.reshape(-1, 4))
