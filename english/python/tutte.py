import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def weights(P, T, kind):
    """Matrix W, with the weight of the edge (i, j) in row
    i: 'uniform', 'cotangent' or 'mean value'."""
    I, J, w = [], [], []
    for k in range(3):
        i, j, l = (T[:, (k + m) % 3] for m in range(3))
        u, v = P[j] - P[i], P[l] - P[i]
        r, s = (np.linalg.norm(z, axis=1) for z in (u, v))
        cos = np.sum(u * v, axis=1) / (r * s)
        if kind == "cotangent":     # angle at i, side jl
            c = cos / np.sqrt(1 - cos**2) / 2
            I += [j, l]
            J += [l, j]
            w += [c, c]
        elif kind == "mean value":  # tangent of the half
            t = np.sqrt((1 - cos) / (1 + cos))
            I += [i, i]
            J += [j, l]
            w += [t / r, t / s]
        else:
            I += [i, j]
            J += [j, i]
            w += [np.ones(len(i))] * 2
    n = len(P)
    I, J, w = map(np.concatenate, (I, J, w))
    W = coo_matrix((w, (I, J)), (n, n)).tocsr()
    if kind == "uniform":
        W.data[:] = 1
    return W


def contour(T):
    """Vertices of the longest boundary, in order."""
    sides = {(a, b) for t in np.asarray(T).tolist()
             for a, b in zip(t, t[1:] + t[:1])}
    nxt = {a: b for a, b in sides if (b, a) not in sides}
    cycles = []
    while nxt:
        c = [next(iter(nxt))]
        while c[-1] in nxt:
            c.append(nxt.pop(c[-1]))
        cycles.append(c[:-1])
    return max(cycles, key=len)


def parametrize_disk(P, T, kind="mean value"):
    """Takes the mesh to a polygon inscribed in the circle,
    with each interior vertex at the average of its
    neighbors."""
    c = contour(T)
    d = np.linalg.norm(P[c] - np.roll(P[c], 1, 0), axis=1)
    a = 2 * np.pi * np.cumsum(d) / d.sum()
    X = np.zeros((len(P), 2))
    X[c] = np.c_[np.cos(a), np.sin(a)]
    W = weights(P, T, kind)
    L = diags(np.asarray(W.sum(axis=1)).ravel()) - W
    m = np.setdiff1d(np.arange(len(P)), c)
    L = L.tocsr()[m]
    X[m] = spsolve(L[:, m].tocsc(), -(L[:, c] @ X[c]))
    return X


def distortion(P, T, X):
    """Singular values of the map from the plane to the
    surface, in each triangle."""
    A = P[T[:, 1:]] - P[T[:, :1]]
    B = X[T[:, 1:]] - X[T[:, :1]]
    return np.linalg.svd(np.linalg.solve(B, A),
                         compute_uv=False)
