import numpy as np


def qualities(E, x):
    """Quality of the elements that join x to the edges (or
    faces) E[m], and the vector that points to the
    positions better than x in each one."""
    n = E.shape[2]
    L = E[:, 1:] - E[:, :1]        # edges of the fixed side
    if n == 2:
        g = np.c_[-L[:, 0, 1], L[:, 0, 0]] / 2
    else:
        g = np.cross(L[:, 0], L[:, 1]) / 6
    V = np.sum(g * (x - E[:, 0]), axis=1)
    d = x - E
    base = sum(np.sum((E[:, i] - E[:, j])**2, axis=1)
               for i in range(n) for j in range(i))
    s = base + np.sum(d * d, axis=(1, 2))
    if n == 2:
        a, da = 4 * 3**.5 * V, 4 * 3**.5
    else:
        a = 12 * np.cbrt(3 * V)**2 * np.sign(V)
        da = 24 / np.cbrt(np.maximum(3 * V, 1e-300))
        da = np.minimum(da, 1e100)[:, None]
    q = a / s
    D = da * g - 2 * q[:, None] * d.sum(axis=1)
    return np.where(V > 0, q, V), np.where(
        V[:, None] > 0, D, g)


def best_point(E, x, steps=60):
    """Position that maximizes the smallest quality around a
    vertex, by the ellipsoid method. E[m]: vertices of
    the side opposite to it in the element m."""
    n = len(x)
    r = 2 * np.linalg.norm(E - x, axis=2).max()
    c, B = np.array(x, float), r * r * np.eye(n)
    better, y = -np.inf, c
    for _ in range(steps):
        q, D = qualities(E, c)
        m = q.argmin()
        if q[m] > better:
            better, y = q[m], c
        b = B @ D[m]
        b /= np.sqrt(D[m] @ b)
        c = c + b / (n + 1)
        B = n * n / (n * n - 1) * (
            B - 2 / (n + 1) * np.outer(b, b))
    return y, better


def optimize_mesh(P, T, free, rounds=3):
    """Takes each free vertex to its best position, one at a
    time."""
    P = np.array(P, float)
    side = [[] for _ in P]
    pair = {2: ((1, 2), (2, 0), (0, 1)),
           3: ((1, 3, 2), (0, 2, 3),
               (0, 3, 1), (0, 1, 2))}
    for t in np.asarray(T).tolist():
        for i, f in zip(t, pair[P.shape[1]]):
            side[i].append([t[k] for k in f])
    for _ in range(rounds):
        for i in free:
            E = P[side[i]]
            y, q = best_point(E, P[i])
            if q > qualities(E, P[i])[0].min():
                P[i] = y
    return P
