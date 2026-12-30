import numpy as np
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import splu


def laplacian(P, T):
    """Matrix S, with (S f)_i = sum of w_ij (f_i - f_j) and
    w_ij half the sum of the cotangents, and area of each
    vertex. The mesh may be in the plane or in space."""
    n, A = len(P), []
    twice = 0
    for k in range(3):
        i, j = T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        u, v = P[i] - P[T[:, k]], P[j] - P[T[:, k]]
        uv = np.sum(u * v, axis=1)
        twice = np.sqrt(np.sum(u * u, axis=1)
                        * np.sum(v * v, axis=1) - uv**2)
        c = uv / twice / 2
        A.append(coo_matrix((c, (i, j)), (n, n)))
    W = sum(A)
    W = (W + W.T).tocsr()
    S = diags(np.asarray(W.sum(axis=1)).ravel()) - W
    m = np.bincount(T.ravel(), np.repeat(twice / 6, 3), n)
    return S.tocsc(), m


def curvature(P, T):
    """Absolute value of the mean curvature at each vertex."""
    S, m = laplacian(P, T)
    return np.linalg.norm(S @ P, axis=1) / (2 * m)


def flux(P, T, dt, steps=1):
    """Mean curvature flow, with implicit steps."""
    for _ in range(steps):
        S, m = laplacian(P, T)
        A = (diags(m) + dt * S).tocsc()
        P = splu(A).solve(m[:, None] * P)
    return P


def taubin(P, T, steps=10, lam=0.5, mu=-0.53):
    """Taubin smoothing, with the average of the neighbors."""
    i, j = np.vstack([T[:, [0, 1]], T[:, [1, 2]],
                      T[:, [2, 0]]]).T
    n = len(P)
    A = coo_matrix((np.ones(len(i)), (i, j)), (n, n))
    A = ((A + A.T) > 0).astype(float)
    g = np.asarray(A.sum(axis=1))
    for _ in range(steps):
        for f in (lam, mu):
            P = P + f * (A @ P / g - P)
    return P


def edit(P, T, anchors, target, weight=10.0):
    """Takes the anchors to target and keeps, in the least
    squares sense, the position of each vertex relative
    to its neighbors."""
    S, _ = laplacian(P, T)
    k = len(anchors)
    C = coo_matrix((np.full(k, weight), (range(k), anchors)),
                   (k, len(P)))
    A = vstack([S, C]).tocsc()
    b = np.vstack([S @ P, weight * target])
    return splu((A.T @ A).tocsc()).solve(A.T @ b)
