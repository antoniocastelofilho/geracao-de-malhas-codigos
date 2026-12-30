import numpy as np


def qualidades(E, x):
    """Qualidade dos elementos que ligam x aos lados (ou
    faces) E[m], e o vetor que aponta para as posições
    melhores que x em cada um."""
    n = E.shape[2]
    L = E[:, 1:] - E[:, :1]        # lados do lado fixo
    if n == 2:
        g = np.c_[-L[:, 0, 1], L[:, 0, 0]] / 2
    else:
        g = np.cross(L[:, 0], L[:, 1]) / 6
    V = np.sum(g * (x - E[:, 0]), axis=1)
    d = x - E
    base = sum(np.sum((E[:, i] - E[:, j])**2, axis=1)
               for i in range(n) for j in range(i))
    s = base + np.sum(d * d, axis=(1, 2))
    if n == 2:
        a, da = 4 * 3**.5 * V, 4 * 3**.5
    else:
        a = 12 * np.cbrt(3 * V)**2 * np.sign(V)
        da = 24 / np.cbrt(np.maximum(3 * V, 1e-300))
        da = np.minimum(da, 1e100)[:, None]
    q = a / s
    D = da * g - 2 * q[:, None] * d.sum(axis=1)
    return np.where(V > 0, q, V), np.where(
        V[:, None] > 0, D, g)


def melhor_ponto(E, x, passos=60):
    """Posição que maximiza a menor qualidade em volta de
    um vértice, pelo método dos elipsoides. E[m]: vértices
    do lado oposto a ele no elemento m."""
    n = len(x)
    r = 2 * np.linalg.norm(E - x, axis=2).max()
    c, B = np.array(x, float), r * r * np.eye(n)
    melhor, y = -np.inf, c
    for _ in range(passos):
        q, D = qualidades(E, c)
        m = q.argmin()
        if q[m] > melhor:
            melhor, y = q[m], c
        b = B @ D[m]
        b /= np.sqrt(D[m] @ b)
        c = c + b / (n + 1)
        B = n * n / (n * n - 1) * (
            B - 2 / (n + 1) * np.outer(b, b))
    return y, melhor


def otimiza(P, T, livres, voltas=3):
    """Leva cada vértice livre à sua melhor posição, um de
    cada vez."""
    P = np.array(P, float)
    lado = [[] for _ in P]
    par = {2: ((1, 2), (2, 0), (0, 1)),
           3: ((1, 3, 2), (0, 2, 3),
               (0, 3, 1), (0, 1, 2))}
    for t in np.asarray(T).tolist():
        for i, f in zip(t, par[P.shape[1]]):
            lado[i].append([t[k] for k in f])
    for _ in range(voltas):
        for i in livres:
            E = P[lado[i]]
            y, q = melhor_ponto(E, P[i])
            if q > qualidades(E, P[i])[0].min():
                P[i] = y
    return P
