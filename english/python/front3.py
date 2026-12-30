import heapq
import numpy as np


def crosses(p, q, A, B, C):
    """Does the segment pq cut the triangles A, B, C?
    Vectorized, in floating point, with a small slack."""
    e, u, v = q - p, B - A, C - A
    n = np.cross(u, v)
    d = np.sum(n * e, -1)
    d = np.where(np.abs(d) < 1e-14, 1e-14, d)
    w = p - A
    t = -np.sum(n * w, -1) / d
    m = np.cross(e, w)
    r = np.sum(v * m, -1) / d
    s = -np.sum(u * m, -1) / d
    f = 1e-7
    return ((t > -f) & (t < 1 + f) & (r > -f) & (s > -f)
            & (r + s < 1 + f))


def volume(a, b, c, d):
    return np.sum(np.cross(b - a, c - a) * (d - a), -1) / 6


def quality3(a, b, c, d):
    """1 for the regular tetrahedron, 0 for the degenerate
    one."""
    L = sum(np.sum((x - y)**2, -1) for x, y in
            ((a, b), (a, c), (a, d),
             (b, c), (b, d), (c, d)))
    v = np.maximum(volume(a, b, c, d), 0)
    return 12 * (3 * v)**(2 / 3) / L


def fits3(P, F, t, p, i):
    """Does the tetrahedron with face t and vertex p miss
    the faces F of the front, except at common vertices,
    edges and faces?"""
    a, b, c = (P[k] for k in t)
    if volume(a, b, c, p) < 1e-3 * np.linalg.norm(
            np.cross(b - a, c - a))**1.5:
        return False
    V = np.unique(F)
    V = P[V[~np.isin(V, (*t, i))]]
    inside = [volume(*l, V) >= 0 for l in (
        (a, b, c), (a, p, b), (b, p, c), (c, p, a))]
    if np.all(inside, axis=0).any():
        return False
    for k in t:                # new edges x front
        G = F[~np.isin(F, (k, i)).any(1)]
        A, B, C = (P[G[:, j]] for j in range(3))
        if crosses(P[k], p, A, B, C).any():
            return False
    E = np.concatenate([F[:, :2], F[:, 1:], F[:, ::2]])
    for x, y in ((0, 1), (1, 2), (2, 0)):    # new faces
        G = E[~np.isin(E, (t[x], t[y], i)).any(1)]
        if crosses(P[G[:, 0]], P[G[:, 1]],
                 P[t[x]], P[t[y]], p).any():
            return False
    return True


def advance3(P, S, h):
    """Advancing front from the surface S, with the normals
    pointing in. Returns the points, the tetrahedra and
    the faces where the front got stuck."""
    P, T = [np.array(p, float) for p in P], []
    F, queue, held = {}, [], []

    def put(t):
        k = t.index(min(t))
        t = t[k:] + t[:k]
        a, b, c = (P[k] for k in t)
        F[t] = (a + b + c) / 3
        heapq.heappush(queue, (np.linalg.norm(
            np.cross(b - a, c - a)), t))

    def find(a, b, c):
        G = (a, b, c), (b, c, a), (c, a, b)
        return next((t for t in G if t in F), None)

    for t in S:
        put(tuple(map(int, t)))
    still = 0
    while F and still <= len(F):
        if not queue:
            queue, held = held, []
            heapq.heapify(queue)
        area, t = heapq.heappop(queue)
        if t not in F:
            continue
        X = np.array(P)
        a, b, c = (X[k] for k in t)
        n = np.cross(b - a, c - a) / area
        l = np.sqrt(area * 2 / 3**.5)
        d = min(max(h, .7 * l), 1.6 * l)
        o = F[t] + n * np.sqrt(max(d*d - l*l / 3, .2 * d*d))
        G, M = np.array(list(F)), np.array(list(F.values()))
        close = np.linalg.norm(M - o, axis=1) < 3 * d
        G1, V = G[close], np.unique(G[close])
        V = V[~np.isin(V, t)]
        r = np.linalg.norm(X[V] - o, axis=1)
        q = quality3(a, b, c, X[V])
        order = [i for i in V[np.argsort(-q)] if not any(
            find(t[k], t[k-2], int(i)) for k in range(3))]
        goods = [i for i in order if r[V == i][0] < .75 * d]
        i = next((i for i in goods[:6]
                  if fits3(X, G1, t, X[i], i)), None)
        far = (r > max(.55 * d, .4 * h)).all()
        if i is None and far and fits3(X, G1, t, o, -1):
            i = len(P)
            P.append(o)
        if i is None:
            i = next((i for i in order[:40]
                      if fits3(X, G1, t, X[i], i)), None)
        if i is None:                # nothing fits for now
            held.append((area, t))
            still += 1
            continue
        still, i = 0, int(i)
        T.append((*t, i))
        del F[t]
        for x, y in ((0, 1), (1, 2), (2, 0)):
            g = find(t[y], t[x], i)
            if g:               # the face was already in the front
                del F[g]
            else:
                put((t[x], t[y], i))
    return np.array(P), T, list(F)
