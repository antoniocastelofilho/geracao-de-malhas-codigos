import numpy as np
from scipy.sparse.linalg import splu
from laplace import laplacian

# points and weights of a quadrature exact up to degree 5
_a, _b = (6 - 15**.5) / 21, (6 + 15**.5) / 21
POINTS = np.array(
    [(1 / 3, 1 / 3, 1 / 3)]
    + [tuple(np.roll((1 - 2 * a, a, a), k))
       for a in (_a, _b) for k in range(3)])
WEIGHTS = np.array([9 / 40] + [(155 - 15**.5) / 1200] * 3
                 + [(155 + 15**.5) / 1200] * 3)


def area(P, T):
    u, v = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    return (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2


def sides(T):
    """The edges of the mesh and the two triangles of each
    one; on the boundary, the second is -1."""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]],
                        T[:, [2, 0]]])
    E, i = np.unique(np.sort(E, 1), axis=0,
                     return_inverse=True)
    i, t = i.ravel(), np.tile(np.arange(len(T)), 3)
    o = np.argsort(i, kind="stable")
    n = np.bincount(i)
    p = np.cumsum(n) - n
    V = np.full((len(E), 2), -1)
    V[:, 0] = t[o[p]]
    V[n == 2, 1] = t[o[p[n == 2] + 1]]
    return E, V


def solve_system(P, T, f, g=None):
    """Finite elements for -lap u = f, with u = g on the
    boundary, or zero."""
    S, _ = laplacian(P, T)
    A = area(P, T)
    X = np.einsum("qk,tkd->qtd", POINTS, P[T])
    F = np.einsum("q,qt,qk,t->tk", WEIGHTS, f(X), POINTS, A)
    b = np.bincount(T.ravel(), F.ravel(), len(P))
    E, V = sides(T)
    c = np.unique(E[V[:, 1] < 0])
    u = np.zeros(len(P))
    if g is not None:
        u[c] = g(P[c])
    r = np.setdiff1d(np.arange(len(P)), c)
    S = S.tocsr()[r]
    u[r] = splu(S[:, r].tocsc()).solve(
        b[r] - S[:, c] @ u[c])
    return u, b


def gradient(P, T, u):
    """Gradient of u in each triangle."""
    A, g = area(P, T), 0
    for k in range(3):
        e = P[T[:, k - 1]] - P[T[:, k - 2]]
        n = np.stack([-e[:, 1], e[:, 0]], -1)
        g = g + u[T[:, k], None] * n
    return g / (2 * A)[:, None]


def estimate(P, T, u, f):
    """Square of the residual estimator in each triangle."""
    A, G = area(P, T), gradient(P, T, u)
    X = np.einsum("qk,tkd->qtd", POINTS, P[T])
    eta = A**2 * np.einsum("q,qt->t", WEIGHTS, f(X)**2)
    E, V = sides(T)
    E, V = E[V[:, 1] >= 0], V[V[:, 1] >= 0]
    d = P[E[:, 1]] - P[E[:, 0]]
    s = G[V[:, 0]] - G[V[:, 1]]
    J = (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0])**2
    J = J / np.hypot(*d.T)
    for k in (0, 1):
        t = V[:, k]
        eta += np.bincount(t, A[t]**.5 * J, len(T))
    return eta


def mark(eta, theta=0.5):
    """The smallest set with the fraction theta of the
    total."""
    o = np.argsort(-eta)
    s = np.cumsum(eta[o])
    return o[:np.searchsorted(s, theta * s[-1]) + 1]


def bisect(P, T, M):
    """Splits the triangles of M by the newest vertex. The
    edge to split in each triangle joins its first two
    vertices. Returns a conforming mesh."""
    P, T = [*map(tuple, P)], [tuple(map(int, t)) for t in T]
    de = {}

    def put(k, t):
        T[k] = t
        for i in range(3):
            de[t[i - 1], t[i]] = k

    for k, t in enumerate(T):
        put(k, t)

    def part(k, m):
        a, b, c = T[k]
        put(k, (c, a, m))
        T.append(None)
        put(len(T) - 1, (b, c, m))

    def subdivide(k):
        stack = [k]
        while stack:
            a, b, _ = T[stack[-1]]
            j = de.get((b, a))
            if j is not None and T[j][:2] != (b, a):
                stack.append(j)
                continue
            m = len(P)
            P.append(tuple((np.array(P[a]) + P[b]) / 2))
            part(stack.pop(), m)
            if j is not None:
                part(j, m)
            del de[a, b]
            de.pop((b, a), None)

    old = list(T)
    for k in M:
        if T[k] == old[k]:
            subdivide(k)
    return np.array(P), np.array(T)


def hessian(P, T, u):
    """Matrix of second derivatives at each vertex, from the
    polynomial of degree 2 that best fits u at the
    neighbors and at their neighbors."""
    nbr = [set() for _ in P]
    for t in T.tolist():
        for v in t:
            nbr[v].update(t)
    H = np.zeros((len(P), 2, 2))
    for i in range(len(P)):
        z = list(set().union(*(nbr[j] for j in nbr[i])))
        d = P[z] - P[i]
        h = np.abs(d).max(0)
        x, y = (d / h).T
        A = np.stack([1 + 0 * x, x, y, x * x / 2, x * y,
                      y * y / 2], -1)
        c = np.linalg.lstsq(A, u[z], rcond=None)[0]
        H[i] = [[c[3] / h[0]**2, c[4] / h[0] / h[1]],
                [c[4] / h[0] / h[1], c[5] / h[1]**2]]
    return H


def metric(H, eps, hmin, hmax):
    """Metric in which an edge of length 1 gives an
    interpolation error of the order of eps."""
    l, Q = np.linalg.eigh(H)
    l = np.clip(np.abs(l) / (4 * eps), hmax**-2, hmin**-2)
    return (Q * l[..., None, :]) @ np.swapaxes(Q, -1, -2)
