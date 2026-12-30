import numpy as np
from scipy.optimize import linprog
from delaunay3 import FACES


def nucleo(P, C):
    """Ponto que vê todas as faces C de uma cavidade, o
    mais longe possível dos planos delas, e essa
    distância."""
    A, B, D = (P[[t[k] for t in C]] for k in range(3))
    n = np.cross(B - A, D - A)
    n /= np.linalg.norm(n, axis=1)[:, None]
    r = linprog([0, 0, 0, -1], np.c_[-n, np.ones(len(C))],
                -np.sum(n * A, axis=1),
                bounds=[(None, None)] * 4)
    return r.x[:3], r.x[3]


def cavidades(F):
    """Conjuntos de faces ligadas por arestas."""
    F, partes = set(F), []
    while F:
        C, arestas = [F.pop()], set()
        for t in C:
            arestas |= {frozenset((t[k], t[k-1]))
                        for k in range(3)}
            viz = [g for g in F if any(
                frozenset((g[k], g[k-1])) in arestas
                for k in range(3))]
            C += viz
            F -= set(viz)
        partes.append(C)
    return partes


def fecha3(P, T, F, passos=12):
    """Fecha as cavidades em que a frente travou: com um
    ponto que vê todas as faces ou, se não há,
    desmanchando os tetraedros vizinhos e tentando de
    novo."""
    P, T = [tuple(p) for p in P], [tuple(t) for t in T]
    desfeitos = 0
    for _ in range(passos):
        resta = []
        for C in cavidades(F):
            x, r = nucleo(np.array(P), C)
            l = np.mean([np.linalg.norm(np.subtract(
                P[t[0]], P[t[1]])) for t in C])
            if r > 0.02 * l:
                P.append(tuple(x))
                T += [(*t, len(P) - 1) for t in C]
            else:
                resta += C
        if not resta:
            return np.array(P), T, desfeitos
        F = {frozenset(t): t for t in resta}
        fora = {t for t in T if any(
            frozenset(t[i] for i in f) in F for f in FACES)}
        T = [t for t in T if t not in fora]
        desfeitos += len(fora)
        for t in fora:
            for f in FACES:  # a face oposta volta à frente
                s = tuple(t[i] for i in f)
                if F.pop(frozenset(s), None) is None:
                    F[frozenset(s)] = s[::-1]
        F = list(F.values())
    raise ValueError("cavidades não fechadas")
