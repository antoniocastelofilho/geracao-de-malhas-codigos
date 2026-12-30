import numpy as np


def ponto(U, p, B, u):
    """Ponto da curva de grau p com nós U e pontos de
    controle B, pelo algoritmo de de Boor."""
    U = np.asarray(U, float)
    n = len(U) - p - 2         # último ponto de controle
    k = np.searchsorted(U, u, side="right") - 1
    k = min(max(k, p), n)      # U[k] <= u <= U[k + 1]
    d = np.array(B[k - p:k + 1], float)
    for r in range(1, p + 1):
        for j in range(p, r - 1, -1):
            i = k - p + j
            a = (u - U[i]) / (U[i + p + 1 - r] - U[i])
            d[j] = (1 - a) * d[j - 1] + a * d[j]
    return d[p]


def insere_no(U, p, B, u):
    """Insere o nó u sem mudar a curva (Boehm)."""
    U, B = np.asarray(U, float), np.asarray(B, float)
    k = np.searchsorted(U, u, side="right") - 1
    Q = []
    for i in range(k - p + 1, k + 1):
        a = (u - U[i]) / (U[i + p] - U[i])
        Q.append((1 - a) * B[i - 1] + a * B[i])
    B = np.vstack([B[:k - p + 1], Q, B[k:]])
    return np.insert(U, k + 1, u), B


def metrica(s, h, d=1e-5):
    """Métrica do plano dos parâmetros em que os lados que
    medem h(x) na superfície s(u, v) têm comprimento 1."""
    def M(x):
        u, v = x
        a = (s(u + d, v) - s(u - d, v)) / (2 * d)
        b = (s(u, v + d) - s(u, v - d)) / (2 * d)
        G = np.array([[a @ a, a @ b], [a @ b, b @ b]])
        return G / h(x)**2
    return M


def retalho(U, p, V, q, B, u, v):
    """Ponto da superfície com pontos de controle
    B[i, j]."""
    return ponto(V, q, ponto(U, p, B, u), v)
