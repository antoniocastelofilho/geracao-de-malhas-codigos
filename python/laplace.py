import numpy as np
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import splu


def laplaciano(P, T):
    """Matriz S, com (S f)_i = soma de w_ij (f_i - f_j) e
    w_ij a meia soma das cotangentes, e área de cada
    vértice. A malha pode estar no plano ou no espaço."""
    n, A = len(P), []
    dobro = 0
    for k in range(3):
        i, j = T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        u, v = P[i] - P[T[:, k]], P[j] - P[T[:, k]]
        uv = np.sum(u * v, axis=1)
        dobro = np.sqrt(np.sum(u * u, axis=1)
                        * np.sum(v * v, axis=1) - uv**2)
        c = uv / dobro / 2
        A.append(coo_matrix((c, (i, j)), (n, n)))
    W = sum(A)
    W = (W + W.T).tocsr()
    S = diags(np.asarray(W.sum(axis=1)).ravel()) - W
    m = np.bincount(T.ravel(), np.repeat(dobro / 6, 3), n)
    return S.tocsc(), m


def curvatura(P, T):
    """Módulo da curvatura média em cada vértice."""
    S, m = laplaciano(P, T)
    return np.linalg.norm(S @ P, axis=1) / (2 * m)


def fluxo(P, T, dt, passos=1):
    """Fluxo de curvatura média, com passos implícitos."""
    for _ in range(passos):
        S, m = laplaciano(P, T)
        A = (diags(m) + dt * S).tocsc()
        P = splu(A).solve(m[:, None] * P)
    return P


def taubin(P, T, passos=10, lam=0.5, mu=-0.53):
    """Suavização de Taubin, com a média dos vizinhos."""
    i, j = np.vstack([T[:, [0, 1]], T[:, [1, 2]],
                      T[:, [2, 0]]]).T
    n = len(P)
    A = coo_matrix((np.ones(len(i)), (i, j)), (n, n))
    A = ((A + A.T) > 0).astype(float)
    g = np.asarray(A.sum(axis=1))
    for _ in range(passos):
        for f in (lam, mu):
            P = P + f * (A @ P / g - P)
    return P


def edita(P, T, ancoras, alvo, peso=10.0):
    """Leva as âncoras a alvo e mantém, no sentido dos
    mínimos quadrados, a posição de cada vértice em relação
    aos vizinhos."""
    S, _ = laplaciano(P, T)
    k = len(ancoras)
    C = coo_matrix((np.full(k, peso), (range(k), ancoras)),
                   (k, len(P)))
    A = vstack([S, C]).tocsc()
    b = np.vstack([S @ P, peso * alvo])
    return splu((A.T @ A).tocsc()).solve(A.T @ b)
