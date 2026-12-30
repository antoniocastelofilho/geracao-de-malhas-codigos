import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def metrics(X):
    """J, g11, g12 and g22 at the interior nodes of the grid
    X[i, j], by centered differences."""
    a = (X[2:, 1:-1] - X[:-2, 1:-1]) / 2
    b = (X[1:-1, 2:] - X[1:-1, :-2]) / 2
    g = [np.sum(u * v, axis=-1)
         for u, v in ((a, a), (a, b), (b, b))]
    return det(a, b), *g


def fluxes(X, N):
    """Coefficients of the flux (g22 u_xi - g12 u_eta) / J
    at the middle of the edges (i, j)-(i + 1, j), with j
    interior."""
    a = X[1:, 1:-1] - X[:-1, 1:-1]
    b = (X[1:, 2:] - X[1:, :-2]
         + X[:-1, 2:] - X[:-1, :-2]) / 4
    J = np.abs(det(a, b))
    p, q = np.sum(b * b, -1) / J, np.sum(a * b, -1) / J / 4
    return [(N[1:, 1:-1], p), (N[:-1, 1:-1], -p),
            (N[1:, 2:], -q), (N[1:, :-2], q),
            (N[:-1, 2:], -q), (N[:-1, :-2], q)]


def matrix(X, ring=False):
    """Matrix of the fluxes at the interior nodes of the
    grid X, and the area of each one. In a ring, the
    first row i is joined to the last."""
    N = np.arange(X[..., 0].size).reshape(X.shape[:2])
    k = N.size
    if ring:
        X = np.concatenate([X[-1:], X, X[:1]])
        N = np.concatenate([N[-1:], N, N[:1]])
    R = N[1:-1, 1:-1]
    I, C, V = [], [], []
    for Y, M, S in ((X, N, R),
                    (X.swapaxes(0, 1), N.T, R.T)):
        for c, v in fluxes(Y, M):
            for s, z in ((1, slice(1, None)),
                         (-1, slice(None, -1))):
                I.append(S.ravel())
                C.append(c[z].ravel())
                V.append(s * v[z].ravel())
    I, C, V = map(np.concatenate, (I, C, V))
    F = np.zeros(k)
    F[R] = np.abs(metrics(X)[0])
    return coo_matrix((V, (I, C)), (k, k)).tocsr(), F


def solve_system(X, U, f=0, ring=False):
    """Solves lap u = f on the grid X, with the boundary
    values given in U. f: number or values at the
    interior nodes."""
    A, F = matrix(X, ring)
    r, b = np.flatnonzero(F), np.flatnonzero(F == 0)
    u = U.ravel().copy()
    F, A = F[r] * np.ravel(f), A[r]
    u[r] = spsolve(A[:, r].tocsc(), F - A[:, b] @ u[b])
    return u.reshape(U.shape)


def joukowski(z, c=-.1 + .08j, slack=1.03):
    """Image of the unit circle |z| = 1, and of its outside,
    by z -> w + 1 / w, with w = c + r z."""
    w = c + slack * abs(1 - c) * z
    return w + 1 / w


def stream(x, alpha=.1, c=-.1 + .08j, slack=1.03):
    """Stream function of the inviscid flow around the
    profile, with the air coming at the angle alpha."""
    r = slack * abs(1 - c)
    s = np.sqrt(x - 2 + 0j) * np.sqrt(x + 2 + 0j)
    w = (x + s) / 2
    z = (w - c) / r * np.exp(-1j * alpha)
    zs = (1 - c) / abs(1 - c) * np.exp(-1j * alpha)
    k = -2 * zs.imag
    return r * (z + 1 / z + 1j * k * np.log(z)).imag
