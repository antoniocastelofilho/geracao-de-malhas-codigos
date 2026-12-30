import heapq
import numpy as np
from scipy.spatial import cKDTree


def normais(X, k=12):
    """Normais dos pontos X: plano mais próximo dos k
    vizinhos, com o sentido propagado por uma árvore
    geradora mínima."""
    viz = cKDTree(X).query(X, k + 1)[1]
    N = np.empty_like(X)
    for i, v in enumerate(viz):
        Y = X[v] - X[v].mean(axis=0)
        N[i] = np.linalg.eigh(Y.T @ Y)[1][:, 0]
    G = [set(v[1:]) for v in viz.tolist()]
    for i, v in enumerate(viz.tolist()):
        for j in v[1:]:
            G[j].add(i)
    raiz = int(np.argmax(X[:, 2]))       # o ponto mais alto
    if N[raiz, 2] < 0:
        N[raiz] *= -1
    visto, fila = set(), [(0.0, raiz, raiz)]
    while fila:                          # algoritmo de Prim
        _, i, pai = heapq.heappop(fila)
        if i in visto:
            continue
        visto.add(i)
        if N[i] @ N[pai] < 0:
            N[i] *= -1
        for j in G[i] - visto:
            c = 1 - abs(N[i] @ N[j])
            heapq.heappush(fila, (c, j, i))
    if len(visto) < len(X):
        raise ValueError("vizinhança desconexa: aumente k")
    return N
