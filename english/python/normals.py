import heapq
import numpy as np
from scipy.spatial import cKDTree


def normals(X, k=12):
    """Normals of the points X: closest plane to the k
    neighbors, with the sense propagated along a minimum
    spanning tree."""
    nbr = cKDTree(X).query(X, k + 1)[1]
    N = np.empty_like(X)
    for i, v in enumerate(nbr):
        Y = X[v] - X[v].mean(axis=0)
        N[i] = np.linalg.eigh(Y.T @ Y)[1][:, 0]
    G = [set(v[1:]) for v in nbr.tolist()]
    for i, v in enumerate(nbr.tolist()):
        for j in v[1:]:
            G[j].add(i)
    root = int(np.argmax(X[:, 2]))       # the highest point
    if N[root, 2] < 0:
        N[root] *= -1
    seen, queue = set(), [(0.0, root, root)]
    while queue:                          # Prim's algorithm
        _, i, parent = heapq.heappop(queue)
        if i in seen:
            continue
        seen.add(i)
        if N[i] @ N[parent] < 0:
            N[i] *= -1
        for j in G[i] - seen:
            c = 1 - abs(N[i] @ N[j])
            heapq.heappush(queue, (c, j, i))
    if len(seen) < len(X):
        raise ValueError("disconnected neighborhood: increase k")
    return N
