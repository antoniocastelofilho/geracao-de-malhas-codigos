import numpy as np
from scipy.sparse import coo_matrix, vstack


def lines(V, B, n):
    """Matrix with one row per spring: row m applies the
    vectors B[m, j] to the displacements of the vertices
    V[m, j]."""
    m, k, D = B.shape
    i = np.repeat(np.arange(m), k * D)
    j = (D * V[:, :, None] + np.arange(D)).ravel()
    return coo_matrix((B.ravel(), (i, j)), (m, D * n))


def gradients(P, T):
    """Gradients of the barycentric coordinates, one for
    each vertex of each triangle or tetrahedron."""
    M = np.linalg.inv(P[T[:, 1:]] - P[T[:, :1]])
    G = np.swapaxes(M, 1, 2)
    return np.concatenate([-G.sum(1, keepdims=True), G], 1)


def edges(T):
    m = T.shape[1]
    E = np.vstack([T[:, [i, j]] for j in range(m)
                   for i in range(j)])
    return np.unique(np.sort(E, axis=1), axis=0)


def edge(P, T, p=1):
    """Change of the length l, with stiffness 1/l^p."""
    E = edges(T)
    e = P[E[:, 1]] - P[E[:, 0]]
    s = np.linalg.norm(e, axis=1)[:, None]**(1 + p / 2)
    return lines(E, np.stack([-e / s, e / s], 1), len(P))


def vertex(P, T):
    """Change of each coordinate of the edge, with stiffness
    1/l."""
    E = edges(T)
    l = np.linalg.norm(P[E[:, 1]] - P[E[:, 0]], axis=1)
    A = []
    for u in np.eye(P.shape[1]):
        b = u / np.sqrt(l)[:, None]
        A.append(lines(E, np.stack([-b, b], 1), len(P)))
    return vstack(A)


def angle(P, T):
    """Change of each angle of the triangles, with stiffness
    1/sin^2."""
    A = []
    for i in range(3):
        V = T[:, [i, (i + 1) % 3, (i + 2) % 3]]
        u = P[V[:, 1]] - P[V[:, 0]]
        w = P[V[:, 2]] - P[V[:, 0]]
        r, s = np.sum(u * u, axis=1), np.sum(w * w, axis=1)
        a = np.c_[-u[:, 1], u[:, 0]] / r[:, None]
        b = np.c_[-w[:, 1], w[:, 0]] / s[:, None]
        sen = np.linalg.det(np.stack([u, w], 1)) / np.sqrt(
            r * s)
        B = np.stack([a - b, -a, b], 1) / sen[:, None, None]
        A.append(lines(V, B, len(P)))
    return vstack(A)


def height(P, T, p=2):
    """Change of each height h, with stiffness 1/h^p."""
    G, A = gradients(P, T), []
    for i in range(T.shape[1]):
        g = G[:, i]
        h = 1 / np.linalg.norm(g, axis=1)
        c = np.einsum("mjk,mk->mj", G, g)
        B = c[:, :, None] * g[:, None] * h[:, None, None]**(
            3 - p / 2)
        A.append(lines(T, B, len(P)))
    return vstack(A)


def volume(P, T):
    """Relative change of the area or the volume."""
    return lines(T, gradients(P, T), len(P))
