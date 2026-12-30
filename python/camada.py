import numpy as np
from scipy.optimize import nnls


def alturas(primeira, razao, n):
    """Distâncias das camadas à parede."""
    return primeira * np.cumsum(razao ** np.arange(n))


def direcao(N):
    """O vetor unitário d com o maior valor possível de
    min N[i] . d, e esse valor: o ponto do fecho convexo
    dos N[i] mais próximo da origem."""
    M = 1e4
    A = np.vstack([N.T, np.full(len(N), M)])
    z = nnls(A, np.array([0, 0, 0, M]))[0]
    z = N.T @ (z / z.sum())
    r = np.linalg.norm(z)
    return (z / r, r) if r > 1e-6 else (z, 0.0)


def normais(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]],
                 P[T[:, 2]] - P[T[:, 0]])
    return n / np.linalg.norm(n, axis=1)[:, None]


def direcoes(P, T, voltas=0):
    """Direção de cada vértice. Os passos de voltas
    aproximam direções vizinhas, sem perder a folga."""
    N, em = normais(P, T), [[] for _ in P]
    for i, t in enumerate(T.tolist()):
        for v in t:
            em[v].append(i)
    D, r = map(np.array, zip(*(direcao(N[e]) for e in em)))
    viz = [np.setdiff1d(T[e], v) for v, e in enumerate(em)]
    for _ in range(voltas):
        for v, e in enumerate(em):
            d = D[v] + D[viz[v]].mean(0)
            d /= np.linalg.norm(d)
            if (N[e] @ d).min() > .8 * r[v]:
                D[v] = d
    return D, r


def alcance(P, T, D):
    """Até que distância os prismas de cada triângulo são
    válidos: a menor raiz positiva de três polinômios."""
    a, b = (P[T[:, k]] - P[T[:, 0]] for k in (1, 2))
    p, q = (D[T[:, k]] - D[T[:, 0]] for k in (1, 2))
    s = np.full(len(T), np.inf)
    for k in range(3):
        d = D[T[:, k]]
        c = [np.sum(x * d, axis=1) for x in (
            np.cross(p, q), np.cross(a, q) + np.cross(p, b),
            np.cross(a, b))]
        for m, c2 in enumerate(np.stack(c, 1)):
            r = np.roots(c2)
            r = r[np.abs(r.imag) < 1e-12].real
            s[m] = min([s[m], *r[r > 0]]) * (c2[2] > 0)
    return s


def prismas(P, T, D, s):
    """Camadas de prismas entre as distâncias s."""
    n = len(P)
    X = np.vstack([P] + [P + t * D for t in s])
    W = np.vstack([np.c_[T + n*i, T + n*(i + 1)]
                   for i in range(len(s))])
    return X, W


def corta(W):
    """Três tetraedros por prisma, com a regra do menor
    índice."""
    from recheio import prisma
    return np.array([t for w in W.tolist()
                     for t in prisma(w[:3], w[3:])])
