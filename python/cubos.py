import numpy as np

CANTOS = np.array([
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def segmentos(c, f):
    """Segmentos da superfície na face de cantos c, vista
    de fora: de cada aresta em que o sinal passa de - a +,
    a uma em que passa de + a -."""
    p = [x >= 0 for x in f]
    q = p[1:] + p[:1]
    muda = lambda a, b: [k for k in range(4)
                         if (p[k], q[k]) == (a, b)]
    sobe, desce = muda(False, True), muda(True, False)
    if len(sobe) == 2:
        s = (f[0] * f[2] - f[1] * f[3]) / (f[0] + f[2]
                                           - f[1] - f[3])
        passo = 3 if s >= 0 else 1   # valor na sela
        desce = [(k + passo) % 4 for k in sobe]
    aresta = lambda k: frozenset((c[k], c[(k + 1) % 4]))
    return [(aresta(i), aresta(j))
            for i, j in zip(sobe, desce)]


def leque(c):
    """Triângulos do ciclo c de arestas, sem diagonais em
    faces do cubo; None no lugar do centro, se ele for
    preciso."""
    n = len(c)
    face = lambda e, g: any(len({v[k] for v in e | g}) == 1
                            for k in range(3))
    for _ in range(n):
        if not any(face(c[0], c[k])
                   for k in range(2, n - 1)):
            return [(c[0], c[k + 1], c[k])
                    for k in range(1, n - 1)]
        c = c[1:] + c[:1]
    return [(None, c[k], c[k - 1]) for k in range(n)]


def cubos_marchantes(f, a, h, N):
    """Superfície f = 0 em N[0] x N[1] x N[2] cubos de
    lado h. Uma face ambígua é decidida do mesmo modo nos
    dois cubos."""
    I = np.indices(np.array(N) + 1).reshape(3, -1).T
    F = f(np.asarray(a) + h * I).reshape(np.array(N) + 1)
    C = np.indices(N).reshape(3, -1).T
    W = F[tuple(np.moveaxis(C[:, None] + CANTOS, -1, 0))]
    muda = (W.min(1) < 0) & (W.max(1) >= 0)
    P, T, ind = [], [], {}

    def ponto(e, ciclo):
        if e is None:
            P.append(np.mean([P[ind[g]] for g in ciclo], 0))
            return len(P) - 1
        if e not in ind:
            u, v = map(np.array, e)
            r = F[tuple(u)] / (F[tuple(u)] - F[tuple(v)])
            ind[e] = len(P)
            P.append(np.asarray(a) + h * (u + r * (v - u)))
        return ind[e]

    for c, w in zip(C[muda], W[muda]):
        canto = [tuple(x) for x in (c + CANTOS).tolist()]
        prox = dict(s for g in FACES for s in segmentos(
            [canto[k] for k in g], [w[k] for k in g]))
        while prox:                      # fecha os ciclos
            e = ini = next(iter(prox))
            ciclo = []
            while True:
                ciclo.append(e)
                ponto(e, None)
                e = prox.pop(e)
                if e == ini:
                    break
            L = leque(ciclo)
            m = ponto(L[0][0], ciclo)
            T += [(m, ind[x], ind[y]) for _, x, y in L]
    return np.array(P), np.array(T)
