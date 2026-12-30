import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def rings(Q):
    """For each interior vertex with four neighbors, itself
    and the eight around it, in order: east, northeast,
    north... For the other interior ones, the list of
    neighbors."""
    em = {}
    for q in np.asarray(Q).tolist():
        for k, v in enumerate(q):
            em.setdefault(v, {})[q[k - 3]] = (
                q[k - 2], q[k - 1])
    A, E = [], {}
    for v, d in em.items():
        a = next(iter(d))
        ring = [a]
        while ring[-1] in d and len(ring) < 2 * len(d) + 1:
            ring += d[ring[-1]]
        if ring[-1] != a:
            continue                     # on the boundary
        if len(d) == 4:
            A.append([v, *ring[:-1]])
        else:
            E[v] = ring[:-1:2]
    return np.array(A), E


def system(X, A, p, q):
    """Coefficients of each row of A, in the order of the
    ring, with the metric of X and the controls p and q."""
    c, l, ne, n, no, o, so, s, se = X[A].transpose(1, 0, 2)
    a, b = (l - o) / 2, (n - s) / 2
    g11, g12, g22 = (np.sum(u * v, axis=1)
                     for u, v in ((a, a), (a, b), (b, b)))
    m, z = np.abs(g12), np.where(g12 > 0, g12, 0)
    W = np.stack([
        2 * (m - g11 - g22),
        g22 * (1 + p / 2) - m, m - z,
        g11 * (1 + q / 2) - m, z,
        g22 * (1 - p / 2) - m, m - z,
        g11 * (1 - q / 2) - m, z], axis=1)
    return W / (g11 + g22)[:, None]


def winslow(X, Q, p=0, q=0, tol=1e-8, rounds=200):
    """Solves the Winslow equations on the mesh of
    quadrilaterals X, Q, with the boundary fixed.
    Vertices with another number of neighbors go to their
    average. p and q: controls, numbers or one value per
    row of rings(Q)."""
    X = np.array(X, float)
    A, E = rings(Q)
    free = np.concatenate([A[:, 0], np.array([*E], int)])
    I = [np.repeat(A[:, 0], 9)] + [[v] * (len(w) + 1)
                                   for v, w in E.items()]
    J = [A.ravel()] + [[v, *w] for v, w in E.items()]
    F = [[-1.0] + [1 / len(w)] * len(w) for w in E.values()]
    I, J = np.concatenate(I), np.concatenate(J)
    hold = np.setdiff1d(np.arange(len(X)), free)
    scale = np.ptp(X, axis=0).max()
    for k in range(1, rounds + 1):
        W = system(X, A, p, q)
        V = np.concatenate([W.ravel(), *F])
        M = coo_matrix((V, (I, J)), (len(X),) * 2).tocsr()
        M = M[free]
        Y = splu(M[:, free].tocsc()).solve(
            -(M[:, hold] @ X[hold]))
        d = np.abs(Y - X[free]).max()
        X[free] = Y
        if d < tol * scale:
            break
    return X, k
