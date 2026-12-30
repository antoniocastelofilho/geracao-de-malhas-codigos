from collections import deque
from itertools import combinations
import numpy as np
from kuhn import locate, pivot, simplex


def vertex(W, F):
    """Zero of the linear interpolation of F in the simplex
    W, of dimension k, or None if it is outside."""
    M = np.vstack([np.ones(len(W)), np.array(F).T])
    if abs(np.linalg.det(M)) < 1e-14:
        return None
    lam = np.linalg.solve(M, np.eye(len(W))[0])
    return lam @ np.array(W) if lam.min() >= 0 else None


def follow(F, a, h, x0, limit=10**6):
    """Approximation of F = 0, with F from R^n to R^k,
    starting at the simplex that contains x0, by pivoting
    in K1 with side h. Returns the vertices, the cells
    and the number of evaluations."""
    a, val, ind, P, C = np.asarray(a), {}, {}, [], []

    def f(v):
        if v not in val:
            y = np.atleast_1d(F(a + h * np.array(v)))
            val[v] = y + 1e-9 ** np.arange(1, len(y) + 1)
        return val[v]                # small perturbation

    ini = locate((np.asarray(x0) - a) / h)[:2]
    k, n = len(f(ini[0])), len(a)
    seen, queue = {ini}, deque([ini])
    while queue and len(seen) < limit:
        s = queue.popleft()
        S, cel, outflow = simplex(*s), [], set()
        for g in combinations(range(n + 1), k + 1):
            W = tuple(sorted(S[i] for i in g))
            if W not in ind:
                x = vertex(W, [f(w) for w in W])
                ind[W] = None if x is None else len(P)
                if x is not None:
                    P.append(a + h * x)
            if ind[W] is not None:   # faces that contain it
                cel.append(ind[W])
                outflow |= set(range(n + 1)) - set(g)
        if cel:
            C.append(cel)
        for i in outflow if C else range(n + 1):
            v = pivot(*s, i)
            if v not in seen:
                seen.add(v)
                queue.append(v)
    return np.array(P), C, len(val)
