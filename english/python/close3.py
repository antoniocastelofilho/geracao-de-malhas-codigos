import numpy as np
from scipy.optimize import linprog
from delaunay3 import FACES


def kernel(P, C):
    """Point that sees all the faces C of a cavity, as far
    as possible from their planes, and that distance."""
    A, B, D = (P[[t[k] for t in C]] for k in range(3))
    n = np.cross(B - A, D - A)
    n /= np.linalg.norm(n, axis=1)[:, None]
    r = linprog([0, 0, 0, -1], np.c_[-n, np.ones(len(C))],
                -np.sum(n * A, axis=1),
                bounds=[(None, None)] * 4)
    return r.x[:3], r.x[3]


def cavities(F):
    """Sets of faces connected by edges."""
    F, parts = set(F), []
    while F:
        C, edges = [F.pop()], set()
        for t in C:
            edges |= {frozenset((t[k], t[k-1]))
                        for k in range(3)}
            nbr = [g for g in F if any(
                frozenset((g[k], g[k-1])) in edges
                for k in range(3))]
            C += nbr
            F -= set(nbr)
        parts.append(C)
    return parts


def close3(P, T, F, steps=12):
    """Closes the cavities where the front got stuck: with a
    point that sees all the faces or, if there is none,
    by undoing the neighboring tetrahedra and trying
    again."""
    P, T = [tuple(p) for p in P], [tuple(t) for t in T]
    undone = 0
    for _ in range(steps):
        remains = []
        for C in cavities(F):
            x, r = kernel(np.array(P), C)
            l = np.mean([np.linalg.norm(np.subtract(
                P[t[0]], P[t[1]])) for t in C])
            if r > 0.02 * l:
                P.append(tuple(x))
                T += [(*t, len(P) - 1) for t in C]
            else:
                remains += C
        if not remains:
            return np.array(P), T, undone
        F = {frozenset(t): t for t in remains}
        outside = {t for t in T if any(
            frozenset(t[i] for i in f) in F for f in FACES)}
        T = [t for t in T if t not in outside]
        undone += len(outside)
        for t in outside:
            for f in FACES:  # the opposite face goes back to the front
                s = tuple(t[i] for i in f)
                if F.pop(frozenset(s), None) is None:
                    F[frozenset(s)] = s[::-1]
        F = list(F.values())
    raise ValueError("cavities not closed")
