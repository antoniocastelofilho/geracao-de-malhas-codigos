import numpy as np
from scipy.sparse.linalg import splu
from laplace import laplaciano

# pontos e pesos de uma integração exata até o grau 5
_a, _b = (6 - 15**.5) / 21, (6 + 15**.5) / 21
PONTOS = np.array(
    [(1 / 3, 1 / 3, 1 / 3)]
    + [tuple(np.roll((1 - 2 * a, a, a), k))
       for a in (_a, _b) for k in range(3)])
PESOS = np.array([9 / 40] + [(155 - 15**.5) / 1200] * 3
                 + [(155 + 15**.5) / 1200] * 3)


def area(P, T):
    u, v = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    return (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2


def lados(T):
    """Os lados da malha e os dois triângulos de cada um; no
    contorno, o segundo é -1."""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]],
                        T[:, [2, 0]]])
    E, i = np.unique(np.sort(E, 1), axis=0,
                     return_inverse=True)
    i, t = i.ravel(), np.tile(np.arange(len(T)), 3)
    o = np.argsort(i, kind="stable")
    n = np.bincount(i)
    p = np.cumsum(n) - n
    V = np.full((len(E), 2), -1)
    V[:, 0] = t[o[p]]
    V[n == 2, 1] = t[o[p[n == 2] + 1]]
    return E, V


def resolve(P, T, f, g=None):
    """Elementos finitos para -lap u = f, com u = g no
    contorno, ou zero."""
    S, _ = laplaciano(P, T)
    A = area(P, T)
    X = np.einsum("qk,tkd->qtd", PONTOS, P[T])
    F = np.einsum("q,qt,qk,t->tk", PESOS, f(X), PONTOS, A)
    b = np.bincount(T.ravel(), F.ravel(), len(P))
    E, V = lados(T)
    c = np.unique(E[V[:, 1] < 0])
    u = np.zeros(len(P))
    if g is not None:
        u[c] = g(P[c])
    r = np.setdiff1d(np.arange(len(P)), c)
    S = S.tocsr()[r]
    u[r] = splu(S[:, r].tocsc()).solve(
        b[r] - S[:, c] @ u[c])
    return u, b


def gradiente(P, T, u):
    """Gradiente de u em cada triângulo."""
    A, g = area(P, T), 0
    for k in range(3):
        e = P[T[:, k - 1]] - P[T[:, k - 2]]
        n = np.stack([-e[:, 1], e[:, 0]], -1)
        g = g + u[T[:, k], None] * n
    return g / (2 * A)[:, None]


def estima(P, T, u, f):
    """Quadrado do estimador residual em cada triângulo."""
    A, G = area(P, T), gradiente(P, T, u)
    X = np.einsum("qk,tkd->qtd", PONTOS, P[T])
    eta = A**2 * np.einsum("q,qt->t", PESOS, f(X)**2)
    E, V = lados(T)
    E, V = E[V[:, 1] >= 0], V[V[:, 1] >= 0]
    d = P[E[:, 1]] - P[E[:, 0]]
    s = G[V[:, 0]] - G[V[:, 1]]
    J = (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0])**2
    J = J / np.hypot(*d.T)
    for k in (0, 1):
        t = V[:, k]
        eta += np.bincount(t, A[t]**.5 * J, len(T))
    return eta


def marca(eta, teta=0.5):
    """O menor conjunto com a fração teta do total."""
    o = np.argsort(-eta)
    s = np.cumsum(eta[o])
    return o[:np.searchsorted(s, teta * s[-1]) + 1]


def bissecta(P, T, M):
    """Divide os triângulos de M pelo vértice mais novo. O
    lado a dividir de cada triângulo é o que liga os seus
    dois primeiros vértices. Devolve uma malha conforme."""
    P, T = [*map(tuple, P)], [tuple(map(int, t)) for t in T]
    de = {}

    def poe(k, t):
        T[k] = t
        for i in range(3):
            de[t[i - 1], t[i]] = k

    for k, t in enumerate(T):
        poe(k, t)

    def parte(k, m):
        a, b, c = T[k]
        poe(k, (c, a, m))
        T.append(None)
        poe(len(T) - 1, (b, c, m))

    def divide(k):
        pilha = [k]
        while pilha:
            a, b, _ = T[pilha[-1]]
            j = de.get((b, a))
            if j is not None and T[j][:2] != (b, a):
                pilha.append(j)
                continue
            m = len(P)
            P.append(tuple((np.array(P[a]) + P[b]) / 2))
            parte(pilha.pop(), m)
            if j is not None:
                parte(j, m)
            del de[a, b]
            de.pop((b, a), None)

    velho = list(T)
    for k in M:
        if T[k] == velho[k]:
            divide(k)
    return np.array(P), np.array(T)


def hessiana(P, T, u):
    """Matriz das derivadas segundas em cada vértice, pelo
    polinômio de grau 2 que melhor se ajusta a u nos
    vizinhos e nos vizinhos deles."""
    viz = [set() for _ in P]
    for t in T.tolist():
        for v in t:
            viz[v].update(t)
    H = np.zeros((len(P), 2, 2))
    for i in range(len(P)):
        z = list(set().union(*(viz[j] for j in viz[i])))
        d = P[z] - P[i]
        h = np.abs(d).max(0)
        x, y = (d / h).T
        A = np.stack([1 + 0 * x, x, y, x * x / 2, x * y,
                      y * y / 2], -1)
        c = np.linalg.lstsq(A, u[z], rcond=None)[0]
        H[i] = [[c[3] / h[0]**2, c[4] / h[0] / h[1]],
                [c[4] / h[0] / h[1], c[5] / h[1]**2]]
    return H


def metrica(H, eps, hmin, hmax):
    """Métrica em que um lado de comprimento 1 dá erro de
    interpolação da ordem de eps."""
    l, Q = np.linalg.eigh(H)
    l = np.clip(np.abs(l) / (4 * eps), hmax**-2, hmin**-2)
    return (Q * l[..., None, :]) @ np.swapaxes(Q, -1, -2)
