import numpy as np

# corners in the order of mate3: bottom and top, counterclockwise
CUBE = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                 (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
# each corner and its three neighbors, with positive volume
CREASES = np.array([(0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6),
                   (3, 0, 2, 7), (4, 7, 5, 0), (5, 4, 6, 1),
                   (6, 5, 7, 2), (7, 6, 4, 3)])
SIDES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def coefficients(X):
    """The 27 Bernstein coefficients of the Jacobian of each
    hexahedron X[m]. If they are positive, the Jacobian
    is positive in the whole cell."""
    Y = np.empty((len(X), 2, 2, 2, 3))
    for v, (i, j, k) in enumerate(CUBE):
        Y[:, i, j, k] = X[:, v]
    a, b, c = (np.diff(Y, axis=d) for d in (1, 2, 3))
    C = np.zeros((len(X), 3, 3, 3))
    weight = np.array([1, 2, 1])           # how many pairs add up
    for j, k, i, l, m, n in np.ndindex(*[2] * 6):
        d = np.einsum("mi,mi->m", a[:, 0, j, k], np.cross(
            b[:, i, 0, l], c[:, m, n, 0]))
        C[:, i + m, j + n, k + l] += d
    return C / (weight[:, None, None] * weight[:, None] * weight)


def creases(H):
    """The eight corner tetrahedra of each hexahedron."""
    return np.asarray(H)[:, CREASES].reshape(-1, 4)


def grade(P, H):
    """Smallest scaled Jacobian of the corners of each cell:
    1 for the cube, negative if a corner is inside out."""
    X = P[creases(H)]
    E = X[:, 1:] - X[:, :1]
    s = np.linalg.det(E) / np.prod(
        np.linalg.norm(E, axis=2), axis=1)
    return s.reshape(-1, 8).min(1)


def sweep(X, Q, C, N1, N2):
    """Carries the plane mesh X, Q along the curve of points
    C; N1 and N2 are the axes of the plane at each point."""
    n, m = len(X), len(C)
    P = C[:, None] + (X[:, :1] * N1[:, None]
                      + X[:, 1:] * N2[:, None])
    H = np.concatenate([np.c_[Q + n*i, Q + n*(i + 1)]
                        for i in range(m - 1)])
    return P.reshape(-1, 3), H


def in_four(P, T):
    """Each tetrahedron divided into four hexahedra."""
    T, parts, n = np.asarray(T), [P], len(P)

    def news(S):
        nonlocal n
        U, i = np.unique(np.sort(S, 1), axis=0,
                         return_inverse=True)
        parts.append(P[U].mean(1))
        n += len(U)
        return n - len(U) + i.ravel()

    pair = [(i, j) for i in range(4) for j in range(i)]
    trio = [tuple({0, 1, 2, 3} - {i}) for i in range(4)]
    k = len(T)
    e = news(np.vstack([T[:, p] for p in pair])).reshape(6, k)
    f = news(np.vstack([T[:, t] for t in trio])).reshape(4, k)
    o = news(T)
    e = {frozenset(p): e[i] for i, p in enumerate(pair)}
    H = []
    for a, b, c, d in ((0, 1, 2, 3), (1, 0, 3, 2),
                       (2, 3, 0, 1), (3, 2, 1, 0)):
        E = lambda x: e[frozenset((a, x))]
        H.append(np.c_[T[:, a], E(b), f[d], E(c),
                       E(d), f[c], o, f[b]])
    return np.vstack(parts), np.vstack(H)


def boundary(H):
    """Faces that belong to a single cell."""
    F = np.vstack([np.asarray(H)[:, f] for f in SIDES])
    _, i, n = np.unique(np.sort(F, 1), axis=0,
                        return_inverse=True,
                        return_counts=True)
    return F[n[i.ravel()] == 1]


def leaves(H):
    """Class of each edge: the same for the four parallel
    edges of each cell."""
    H = np.asarray(H)
    pair = ((0, 1, 3, 2, 4, 5, 7, 6), (0, 3, 1, 2, 4, 7, 5, 6),
           (0, 4, 1, 5, 2, 6, 3, 7))
    A = np.stack([H[:, p].reshape(-1, 4, 2) for p in pair], 1)
    U, i = np.unique(np.sort(A.reshape(-1, 2), 1), axis=0,
                     return_inverse=True)
    parent = np.arange(len(U))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in i.reshape(-1, 4).tolist():
        r = root(g[0])
        for x in g[1:]:
            parent[root(x)] = r
    return U, np.array([root(x) for x in range(len(U))])


def grid(f, a, h, N, shore=0.35):
    """Cubes of side h well inside f < 0, without the ones
    that touch only at an edge or a vertex."""
    I = np.indices(np.add(N, 1)).reshape(3, -1).T
    inside = f(a + h * I) < -shore * h
    D = inside.reshape(np.add(N, 1))
    c = np.ones(N, bool)
    for i, j, k in CUBE:
        c &= D[i:N[0] + i, j:N[1] + j, k:N[2] + k]
    while True:                    # is the boundary a surface?
        B = np.pad(c, 1).astype(int)
        V = np.stack([B[i:i + N[0] + 1, j:j + N[1] + 1,
                        k:k + N[2] + 1]
                      for i, j, k in CUBE], -1)
        bad = _detach(V)
        remove = np.zeros_like(c)
        for i, j, k in CUBE:
            remove |= bad[i:N[0] + i, j:N[1] + j, k:N[2] + k]
        if not (remove & c).any():
            break
        c &= ~remove
    n = np.arange(D.size).reshape(D.shape)
    H = np.stack([n[i:N[0] + i, j:N[1] + j, k:N[2] + k][c]
                  for i, j, k in CUBE], -1)
    u, H = np.unique(H, return_inverse=True)
    return a + h * I[u], H.reshape(-1, 8)


def _detach(V):
    """Vertices where the cells present, or the missing
    ones, are not connected by faces."""
    nbr = [[w for w in range(8)
            if abs(CUBE[v] - CUBE[w]).sum() == 1]
           for v in range(8)]

    def connected(s):
        if not s:
            return True
        seen, stack = {min(s)}, [min(s)]
        while stack:
            for w in nbr[stack.pop()]:
                if w in s and w not in seen:
                    seen.add(w)
                    stack.append(w)
        return seen == s

    tab = np.array([not (connected({v for v in range(8)
                                 if m >> v & 1})
                         and connected({v for v in range(8)
                                     if not m >> v & 1}))
                    for m in range(256)])
    return tab[(V << np.arange(8)).sum(-1)]


def coat(P, H, project):
    """One cell on each boundary face, up to the surface."""
    F = boundary(H)
    u, i = np.unique(F, return_inverse=True)
    G = i.reshape(-1, 4) + len(P)
    return (np.vstack([P, project(P[u])]),
            np.vstack([H, np.c_[F, G]]),
            np.arange(len(P), len(P) + len(u)))
