import numpy as np


def corta(V, S, F):
    """Triângulos em que a interpolação linear dos valores
    F nos vértices V se anula, em cada tetraedro de S. As
    normais apontam para onde F cresce."""
    pos = F[S] >= 0              # zero conta como positivo
    k = pos.sum(axis=1)
    ordem = np.argsort(pos, axis=1, kind="stable")
    S = np.take_along_axis(S, ordem, axis=1)
    a, b, c = S[k == 3], S[k == 1], S[k == 2]
    L = np.concatenate([             # arestas (menos, mais)
        a[:, [[0, 1], [0, 2], [0, 3]]],
        b[:, [[0, 3], [1, 3], [2, 3]]],
        c[:, [[0, 2], [0, 3], [1, 3]]],
        c[:, [[0, 2], [1, 3], [1, 2]]]])
    E, T = np.unique(L.reshape(-1, 2), axis=0,
                     return_inverse=True)
    T = T.reshape(-1, 3)
    p, q = V[E[:, 0]], V[E[:, 1]]
    t = F[E[:, 0]] / (F[E[:, 0]] - F[E[:, 1]])
    P = p + t[:, None] * (q - p)
    n = np.cross(P[T[:, 1]] - P[T[:, 0]],
                 P[T[:, 2]] - P[T[:, 0]])
    sobe = V[L[:, :, 1]].mean(1) - V[L[:, :, 0]].mean(1)
    troca = np.sum(n * sobe, axis=1) < 0
    T[troca] = T[troca][:, ::-1]
    return P, T
