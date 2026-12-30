import numpy as np
from scipy.sparse.linalg import spsolve


def equilibrio(A, fixos, d, D):
    """Deslocamentos que minimizam |A x|^2 com os valores d
    nos vértices fixos."""
    A = A.tocsc()
    f = np.asarray(fixos)[:, None]
    f = (D * f + np.arange(D)).ravel()
    x = np.zeros(A.shape[1])
    x[f] = d.ravel()
    r = np.setdiff1d(np.arange(len(x)), f)
    L = A[:, r]
    b = -(L.T @ (A[:, f] @ x[f]))
    x[r] = spsolve((L.T @ L).tocsc(), b)
    return x.reshape(-1, D)


def orientados(P, T):
    """Todos os elementos têm área ou volume positivo?"""
    E = P[T[:, 1:]] - P[T[:, :1]]
    return np.linalg.det(E).min() > 0


def move(P, T, fixos, alvo, molas, passo=0.05, menor=1e-4):
    """Leva os vértices fixos a alvo(1) pelo caminho
    alvo(s) e os outros ao equilíbrio. O passo cai à metade
    se algum elemento se inverte. Devolve as posições e o s
    a que se chegou."""
    s = 0.0
    while s < 1:
        h = min(passo, 1 - s)
        A = molas(P, T)
        while True:
            d = equilibrio(A, fixos, alvo(s + h) - P[fixos],
                           P.shape[1])
            if orientados(P + d, T):
                break
            h /= 2
            if h < menor:
                return P, s
        P, s = P + d, (s + h if s + h < 1 - 1e-12 else 1)
    return P, s
