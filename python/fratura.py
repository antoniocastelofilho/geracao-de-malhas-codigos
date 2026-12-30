import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from adapta import area, lados
from molas import gradientes


def bloco(n, fendas):
    """Quadrado [0, n]^2 em quadrados de lado 1, cada um em
    quatro triângulos, com fendas em x = s, y < 1. Os
    vértices das fendas são duplicados."""
    g = np.arange(n + 1.0)
    P = [(x, y) for x in g for y in g]
    v = lambda i, j: i * (n + 1) + j
    outro = {}
    for s in fendas:
        if s > 0:
            outro[s] = len(P)
            P.append((float(s), 0.0))
    T = []
    for i in range(n):
        for j in range(n):
            c = len(P)
            P.append((i + .5, j + .5))
            a = v(i, j)
            if j == 0 and i in outro:      # lado direito
                a = outro[i]
            q = [a, v(i+1, j), v(i+1, j+1), v(i, j+1)]
            T += [(q[k-1], q[k], c) for k in range(4)]
    return np.array(P), np.array(T)


def rocha(P, T, fendas, nu=0.25, p=1.0):
    """Deslocamentos da rocha com as fendas à pressão p. O
    módulo E / (1 - nu^2) vale 1. Há simetria em x = 0 e em
    y = 0. Devolve também a tensão em cada triângulo, os
    lados das fendas e a força da pressão."""
    n, A, G = len(P), area(P, T), gradientes(P, T)
    l = nu / (1 - nu)
    C = np.array([[1, l, 0], [l, 1, 0],
                  [0, 0, (1 - l) / 2]]) / (1 - l**2)
    B = np.zeros((len(T), 3, 6))
    B[:, 0, ::2] = B[:, 2, 1::2] = G[:, :, 0]
    B[:, 1, 1::2] = B[:, 2, ::2] = G[:, :, 1]
    K = np.einsum("tai,ab,tbj,t->tij", B, C, B, A)
    I = np.stack([2 * T, 2 * T + 1], -1).reshape(-1, 6)
    K = coo_matrix((K.ravel(), (np.repeat(I, 6, 1).ravel(),
                                np.tile(I, (1, 6)).ravel())),
                   (2 * n, 2 * n)).tocsr()
    E, V = lados(T)
    x, y = P[E][:, :, 0], P[E][:, :, 1]
    pe = (y <= 1).all(1) & (V[:, 1] < 0) & np.any(
        [(x == s).all(1) for s in fendas], axis=0)
    e = P[E[pe]]
    d = e[:, 1] - e[:, 0]
    w = np.c_[d[:, 1], -d[:, 0]]            # para fora
    c = P[T[V[pe, 0]]].mean(1) - e[:, 0]
    w[np.sum(w * c, 1) > 0] *= -1
    f = np.zeros((n, 2))
    for k in (0, 1):
        np.add.at(f, E[pe][:, k], -p * w / 2)
    solto = np.ones(2 * n, bool)
    solto[2 * np.flatnonzero((P[:, 0] == 0)
                             & (P[:, 1] >= 1))] = False
    if 0 not in fendas:
        solto[2 * np.flatnonzero(P[:, 0] == 0)] = False
    solto[2 * np.flatnonzero(P[:, 1] == 0) + 1] = False
    r, u = np.flatnonzero(solto), np.zeros(2 * n)
    u[r] = splu(K[r][:, r].tocsc()).solve(f.ravel()[r])
    s = np.einsum("ab,tbj,tj->ta", C, B, u[I])
    return u.reshape(-1, 2), s, E[pe], f


def salto(P, T, s, fendas, p=1.0):
    """Quadrado do estimador residual em cada triângulo: o
    que falta para as forças se equilibrarem nos lados."""
    A = area(P, T)
    E, V = lados(T)
    d = P[E[:, 1]] - P[E[:, 0]]
    N = np.c_[d[:, 1], -d[:, 0]]
    t = lambda k: np.c_[
        s[k, 0]*N[:, 0] + s[k, 2]*N[:, 1],
        s[k, 2]*N[:, 0] + s[k, 1]*N[:, 1]]
    dentro = V[:, 1] >= 0
    r = t(V[:, 0]) - np.where(dentro[:, None], t(V[:, 1]), 0)
    x, y = P[E][:, :, 0], P[E][:, :, 1]
    pe = (y <= 1).all(1) & ~dentro & np.any(
        [(x == c).all(1) for c in fendas], axis=0)
    r[pe] += p * N[pe]
    r[(x == 0).all(1) & ~pe, 0] = 0         # simetria
    r[(y == 0).all(1), 1] = 0
    J = np.sum(r**2, 1) / np.hypot(*d.T)
    eta = np.zeros(len(T))
    for k in (0, 1):
        q = dentro if k else slice(None)
        c = 1.0 - .5 * dentro
        eta += np.bincount(V[q, k], (A[V[:, k]]**.5
                                     * c * J)[q], len(T))
    return eta
