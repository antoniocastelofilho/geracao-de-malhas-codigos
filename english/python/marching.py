import numpy as np


def cut(V, S, F):
    """Triangles where the linear interpolation of the
    values F at the vertices V vanishes, in each
    tetrahedron of S. The normals point to where F grows."""
    pos = F[S] >= 0              # zero counts as positive
    k = pos.sum(axis=1)
    order = np.argsort(pos, axis=1, kind="stable")
    S = np.take_along_axis(S, order, axis=1)
    a, b, c = S[k == 3], S[k == 1], S[k == 2]
    L = np.concatenate([             # edges (minus, plus)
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
    climb = V[L[:, :, 1]].mean(1) - V[L[:, :, 0]].mean(1)
    flip = np.sum(n * climb, axis=1) < 0
    T[flip] = T[flip][:, ::-1]
    return P, T
