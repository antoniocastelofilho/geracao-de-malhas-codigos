import numpy as np


def lattice(a, h, N):
    """Body-centered cubic lattice in N[0] x N[1] x N[2]
    cubes of side h: vertices and tetrahedra."""
    N = np.array(N)
    I = np.indices(N + 1).reshape(3, -1).T
    C = np.indices(N).reshape(3, -1).T
    n1, n2 = N[1] + 1, N[2] + 1
    step, m = np.array([n1 * n2, n2, 1]), len(I)
    jump = np.array([N[1] * N[2], N[2], 1])
    center = lambda q: m + q @ jump
    T, e = [], np.eye(3, dtype=int)
    for i in range(3):           # pairs of neighboring centers
        q = C[C[:, i] < N[i] - 1]
        f, u, v = q + e[i], e[i - 2], e[i - 1]
        ring = [f, f + u, f + u + v, f + v]
        for k in range(4):
            T.append(np.c_[center(q), center(f),
                           ring[k] @ step,
                           ring[k - 3] @ step])
    V = np.asarray(a) + h * np.vstack([I, C + .5])
    return V, np.vstack(T)
