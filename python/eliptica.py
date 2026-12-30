import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def aneis(Q):
    """Para cada vértice interno com quatro vizinhos, ele e
    os oito à sua volta, em ordem: leste, nordeste, norte...
    Para os outros internos, a lista dos vizinhos."""
    em = {}
    for q in np.asarray(Q).tolist():
        for k, v in enumerate(q):
            em.setdefault(v, {})[q[k - 3]] = (
                q[k - 2], q[k - 1])
    A, E = [], {}
    for v, d in em.items():
        a = next(iter(d))
        anel = [a]
        while anel[-1] in d and len(anel) < 2 * len(d) + 1:
            anel += d[anel[-1]]
        if anel[-1] != a:
            continue                     # está no contorno
        if len(d) == 4:
            A.append([v, *anel[:-1]])
        else:
            E[v] = anel[:-1:2]
    return np.array(A), E


def sistema(X, A, p, q):
    """Coeficientes de cada linha de A, na ordem do anel,
    com a métrica de X e os controles p e q."""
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


def winslow(X, Q, p=0, q=0, tol=1e-8, voltas=200):
    """Resolve as equações de Winslow na malha de
    quadriláteros X, Q, com o contorno fixo. Vértices com
    outro número de vizinhos vão para a média deles. p e q:
    controles, números ou um valor por linha de aneis(Q)."""
    X = np.array(X, float)
    A, E = aneis(Q)
    livre = np.concatenate([A[:, 0], np.array([*E], int)])
    I = [np.repeat(A[:, 0], 9)] + [[v] * (len(w) + 1)
                                   for v, w in E.items()]
    J = [A.ravel()] + [[v, *w] for v, w in E.items()]
    F = [[-1.0] + [1 / len(w)] * len(w) for w in E.values()]
    I, J = np.concatenate(I), np.concatenate(J)
    preso = np.setdiff1d(np.arange(len(X)), livre)
    escala = np.ptp(X, axis=0).max()
    for k in range(1, voltas + 1):
        W = sistema(X, A, p, q)
        V = np.concatenate([W.ravel(), *F])
        M = coo_matrix((V, (I, J)), (len(X),) * 2).tocsr()
        M = M[livre]
        Y = splu(M[:, livre].tocsc()).solve(
            -(M[:, preso] @ X[preso]))
        d = np.abs(Y - X[livre]).max()
        X[livre] = Y
        if d < tol * escala:
            break
    return X, k
