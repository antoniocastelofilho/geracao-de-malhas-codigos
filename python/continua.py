from collections import deque
from itertools import combinations
import numpy as np
from kuhn import localiza, pivota, simplexo


def vertice(W, F):
    """Zero da interpolação linear de F no simplexo W, de
    dimensão k, ou None se está fora."""
    M = np.vstack([np.ones(len(W)), np.array(F).T])
    if abs(np.linalg.det(M)) < 1e-14:
        return None
    lam = np.linalg.solve(M, np.eye(len(W))[0])
    return lam @ np.array(W) if lam.min() >= 0 else None


def continua(F, a, h, x0, limite=10**6):
    """Aproximação de F = 0, com F de R^n em R^k, a partir
    do simplexo que contém x0, por pivotamento na K1 de
    lado h. Devolve os vértices, as células e o número de
    avaliações."""
    a, val, ind, P, C = np.asarray(a), {}, {}, [], []

    def f(v):
        if v not in val:
            y = np.atleast_1d(F(a + h * np.array(v)))
            val[v] = y + 1e-9 ** np.arange(1, len(y) + 1)
        return val[v]                # perturbação pequena

    ini = localiza((np.asarray(x0) - a) / h)[:2]
    k, n = len(f(ini[0])), len(a)
    visto, fila = {ini}, deque([ini])
    while fila and len(visto) < limite:
        s = fila.popleft()
        S, cel, sai = simplexo(*s), [], set()
        for g in combinations(range(n + 1), k + 1):
            W = tuple(sorted(S[i] for i in g))
            if W not in ind:
                x = vertice(W, [f(w) for w in W])
                ind[W] = None if x is None else len(P)
                if x is not None:
                    P.append(a + h * x)
            if ind[W] is not None:   # faces que a contêm
                cel.append(ind[W])
                sai |= set(range(n + 1)) - set(g)
        if cel:
            C.append(cel)
        for i in sai if C else range(n + 1):
            v = pivota(*s, i)
            if v not in visto:
                visto.add(v)
                fila.append(v)
    return np.array(P), C, len(val)
