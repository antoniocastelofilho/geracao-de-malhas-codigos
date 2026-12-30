import numpy as np


def rede(a, h, N):
    """Rede cúbica de corpo centrado em N[0] x N[1] x N[2]
    cubos de lado h: vértices e tetraedros."""
    N = np.array(N)
    I = np.indices(N + 1).reshape(3, -1).T
    C = np.indices(N).reshape(3, -1).T
    n1, n2 = N[1] + 1, N[2] + 1
    passo, m = np.array([n1 * n2, n2, 1]), len(I)
    salto = np.array([N[1] * N[2], N[2], 1])
    centro = lambda q: m + q @ salto
    T, e = [], np.eye(3, dtype=int)
    for i in range(3):           # pares de centros vizinhos
        q = C[C[:, i] < N[i] - 1]
        f, u, v = q + e[i], e[i - 2], e[i - 1]
        anel = [f, f + u, f + u + v, f + v]
        for k in range(4):
            T.append(np.c_[centro(q), centro(f),
                           anel[k] @ passo,
                           anel[k - 3] @ passo])
    V = np.asarray(a) + h * np.vstack([I, C + .5])
    return V, np.vstack(T)
