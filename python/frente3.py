import heapq
import numpy as np


def cruza(p, q, A, B, C):
    """O segmento pq corta os triângulos A, B, C?
    Vetorial, em ponto flutuante, com uma pequena
    folga."""
    e, u, v = q - p, B - A, C - A
    n = np.cross(u, v)
    d = np.sum(n * e, -1)
    d = np.where(np.abs(d) < 1e-14, 1e-14, d)
    w = p - A
    t = -np.sum(n * w, -1) / d
    m = np.cross(e, w)
    r = np.sum(v * m, -1) / d
    s = -np.sum(u * m, -1) / d
    f = 1e-7
    return ((t > -f) & (t < 1 + f) & (r > -f) & (s > -f)
            & (r + s < 1 + f))


def volume(a, b, c, d):
    return np.sum(np.cross(b - a, c - a) * (d - a), -1) / 6


def qualidade3(a, b, c, d):
    """1 no tetraedro regular, 0 no degenerado."""
    L = sum(np.sum((x - y)**2, -1) for x, y in
            ((a, b), (a, c), (a, d),
             (b, c), (b, d), (c, d)))
    v = np.maximum(volume(a, b, c, d), 0)
    return 12 * (3 * v)**(2 / 3) / L


def serve3(P, F, t, p, i):
    """O tetraedro de face t e vértice p não encontra as
    faces F da frente, fora vértices, arestas e faces
    comuns?"""
    a, b, c = (P[k] for k in t)
    if volume(a, b, c, p) < 1e-3 * np.linalg.norm(
            np.cross(b - a, c - a))**1.5:
        return False
    V = np.unique(F)
    V = P[V[~np.isin(V, (*t, i))]]
    dentro = [volume(*l, V) >= 0 for l in (
        (a, b, c), (a, p, b), (b, p, c), (c, p, a))]
    if np.all(dentro, axis=0).any():
        return False
    for k in t:                # arestas novas x frente
        G = F[~np.isin(F, (k, i)).any(1)]
        A, B, C = (P[G[:, j]] for j in range(3))
        if cruza(P[k], p, A, B, C).any():
            return False
    E = np.concatenate([F[:, :2], F[:, 1:], F[:, ::2]])
    for x, y in ((0, 1), (1, 2), (2, 0)):    # faces novas
        G = E[~np.isin(E, (t[x], t[y], i)).any(1)]
        if cruza(P[G[:, 0]], P[G[:, 1]],
                 P[t[x]], P[t[y]], p).any():
            return False
    return True


def avanco3(P, S, h):
    """Avanço de fronteira a partir da superfície S, com
    as normais para dentro. Devolve os pontos, os
    tetraedros e as faces em que a frente travou."""
    P, T = [np.array(p, float) for p in P], []
    F, fila, presas = {}, [], []

    def poe(t):
        k = t.index(min(t))
        t = t[k:] + t[:k]
        a, b, c = (P[k] for k in t)
        F[t] = (a + b + c) / 3
        heapq.heappush(fila, (np.linalg.norm(
            np.cross(b - a, c - a)), t))

    def acha(a, b, c):
        G = (a, b, c), (b, c, a), (c, a, b)
        return next((t for t in G if t in F), None)

    for t in S:
        poe(tuple(map(int, t)))
    parado = 0
    while F and parado <= len(F):
        if not fila:
            fila, presas = presas, []
            heapq.heapify(fila)
        area, t = heapq.heappop(fila)
        if t not in F:
            continue
        X = np.array(P)
        a, b, c = (X[k] for k in t)
        n = np.cross(b - a, c - a) / area
        l = np.sqrt(area * 2 / 3**.5)
        d = min(max(h, .7 * l), 1.6 * l)
        o = F[t] + n * np.sqrt(max(d*d - l*l / 3, .2 * d*d))
        G, M = np.array(list(F)), np.array(list(F.values()))
        perto = np.linalg.norm(M - o, axis=1) < 3 * d
        G1, V = G[perto], np.unique(G[perto])
        V = V[~np.isin(V, t)]
        r = np.linalg.norm(X[V] - o, axis=1)
        q = qualidade3(a, b, c, X[V])
        ordem = [i for i in V[np.argsort(-q)] if not any(
            acha(t[k], t[k-2], int(i)) for k in range(3))]
        bons = [i for i in ordem if r[V == i][0] < .75 * d]
        i = next((i for i in bons[:6]
                  if serve3(X, G1, t, X[i], i)), None)
        longe = (r > max(.55 * d, .4 * h)).all()
        if i is None and longe and serve3(X, G1, t, o, -1):
            i = len(P)
            P.append(o)
        if i is None:
            i = next((i for i in ordem[:40]
                      if serve3(X, G1, t, X[i], i)), None)
        if i is None:                # por ora, nada serve
            presas.append((area, t))
            parado += 1
            continue
        parado, i = 0, int(i)
        T.append((*t, i))
        del F[t]
        for x, y in ((0, 1), (1, 2), (2, 0)):
            g = acha(t[y], t[x], i)
            if g:               # a face já estava na frente
                del F[g]
            else:
                poe((t[x], t[y], i))
    return np.array(P), T, list(F)
