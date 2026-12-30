import numpy as np
from algebraic import tfi


def sides(B):
    """The four sides of block B, the first opposite to the
    third and the second to the fourth, in the same
    sense."""
    a, b, c, d = B
    return (a, b), (b, c), (d, c), (a, d)


def classes(B):
    """Sides that need the same division: dictionary {side:
    class number}, with side = (smaller, larger)."""
    opposites = {}
    for q in B:
        l = [tuple(sorted(e)) for e in sides(q)]
        for e, f in ((l[0], l[2]), (l[1], l[3])):
            opposites.setdefault(e, []).append(f)
            opposites.setdefault(f, []).append(e)
    group, k = {}, 0
    for e in opposites:
        if e in group:
            continue
        stack = [e]
        while stack:
            f = stack.pop()
            if f not in group:
                group[f] = k
                stack += opposites[f]
        k += 1
    return group


def block_mesh(V, B, n, curves={}):
    """Conforming mesh of quadrilaterals. V: vertices of the
    blocks; B: counterclockwise quadruples; n[k]: cells
    of class k; curves[a, b]: function that takes the
    numbers from 0 to 1 to the curve from a to b."""
    P, line = [np.array(v, float) for v in V], {}
    for (a, b), k in classes(B).items():
        s = np.linspace(0, 1, n[k] + 1)
        if (b, a) in curves:
            X = np.array([curves[b, a](x) for x in 1 - s])
        elif (a, b) in curves:
            X = np.array([curves[a, b](x) for x in s])
        else:
            X = P[a] + s[:, None] * (P[b] - P[a])
        news = range(len(P), len(P) + n[k] - 1)
        P += list(X[1:-1])
        line[a, b] = [a, *news, b]
        line[b, a] = line[a, b][::-1]
    Q = []
    for q in B:
        I, D, C, E = (line[l] for l in sides(q))
        A = np.array(P)
        X = tfi(A[I], A[C], A[E], A[D])
        N = np.zeros(X.shape[:2], int)
        N[:, 0], N[:, -1], N[0], N[-1] = I, C, E, D
        N[1:-1, 1:-1] = len(P) + np.arange(
            N[1:-1, 1:-1].size).reshape(N[1:-1, 1:-1].shape)
        P += list(X[1:-1, 1:-1].reshape(-1, 2))
        Q.append(np.stack([
            N[:-1, :-1], N[1:, :-1], N[1:, 1:], N[:-1, 1:]],
            axis=-1).reshape(-1, 4))
    return np.array(P), np.concatenate(Q)
