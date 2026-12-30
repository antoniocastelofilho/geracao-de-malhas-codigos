import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def metricas(X):
    """J, g11, g12 e g22 nos nós internos da grade
    X[i, j], por diferenças centradas."""
    a = (X[2:, 1:-1] - X[:-2, 1:-1]) / 2
    b = (X[1:-1, 2:] - X[1:-1, :-2]) / 2
    g = [np.sum(u * v, axis=-1)
         for u, v in ((a, a), (a, b), (b, b))]
    return det(a, b), *g


def fluxos(X, N):
    """Coeficientes do fluxo (g22 u_xi - g12 u_eta) / J no
    meio dos lados (i, j)-(i + 1, j), com j interno."""
    a = X[1:, 1:-1] - X[:-1, 1:-1]
    b = (X[1:, 2:] - X[1:, :-2]
         + X[:-1, 2:] - X[:-1, :-2]) / 4
    J = np.abs(det(a, b))
    p, q = np.sum(b * b, -1) / J, np.sum(a * b, -1) / J / 4
    return [(N[1:, 1:-1], p), (N[:-1, 1:-1], -p),
            (N[1:, 2:], -q), (N[1:, :-2], q),
            (N[:-1, 2:], -q), (N[:-1, :-2], q)]


def matriz(X, anel=False):
    """Matriz dos fluxos nos nós internos da grade X, e a
    área de cada um. Em um anel, a primeira linha i se liga à
    última."""
    N = np.arange(X[..., 0].size).reshape(X.shape[:2])
    k = N.size
    if anel:
        X = np.concatenate([X[-1:], X, X[:1]])
        N = np.concatenate([N[-1:], N, N[:1]])
    R = N[1:-1, 1:-1]
    I, C, V = [], [], []
    for Y, M, S in ((X, N, R),
                    (X.swapaxes(0, 1), N.T, R.T)):
        for c, v in fluxos(Y, M):
            for s, z in ((1, slice(1, None)),
                         (-1, slice(None, -1))):
                I.append(S.ravel())
                C.append(c[z].ravel())
                V.append(s * v[z].ravel())
    I, C, V = map(np.concatenate, (I, C, V))
    F = np.zeros(k)
    F[R] = np.abs(metricas(X)[0])
    return coo_matrix((V, (I, C)), (k, k)).tocsr(), F


def resolve(X, U, f=0, anel=False):
    """Resolve lap u = f na grade X, com os valores do bordo
    dados em U. f: número ou valores nos nós internos."""
    A, F = matriz(X, anel)
    r, b = np.flatnonzero(F), np.flatnonzero(F == 0)
    u = U.ravel().copy()
    F, A = F[r] * np.ravel(f), A[r]
    u[r] = spsolve(A[:, r].tocsc(), F - A[:, b] @ u[b])
    return u.reshape(U.shape)


def joukowski(z, c=-.1 + .08j, folga=1.03):
    """Imagem do círculo unitário |z| = 1, e do lado de fora
    dele, por z -> w + 1 / w, com w = c + r z."""
    w = c + folga * abs(1 - c) * z
    return w + 1 / w


def corrente(x, alfa=.1, c=-.1 + .08j, folga=1.03):
    """Função de corrente do escoamento sem viscosidade em
    volta do perfil, com o ar vindo no ângulo alfa."""
    r = folga * abs(1 - c)
    s = np.sqrt(x - 2 + 0j) * np.sqrt(x + 2 + 0j)
    w = (x + s) / 2
    z = (w - c) / r * np.exp(-1j * alfa)
    zs = (1 - c) / abs(1 - c) * np.exp(-1j * alfa)
    k = -2 * zs.imag
    return r * (z + 1 / z + 1j * k * np.log(z)).imag
