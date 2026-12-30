import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def pesos(P, T, tipo):
    """Matriz W, com o peso da aresta (i, j) na linha i:
    'uniforme', 'cotangente' ou 'valor medio'."""
    I, J, w = [], [], []
    for k in range(3):
        i, j, l = (T[:, (k + m) % 3] for m in range(3))
        u, v = P[j] - P[i], P[l] - P[i]
        r, s = (np.linalg.norm(z, axis=1) for z in (u, v))
        cos = np.sum(u * v, axis=1) / (r * s)
        if tipo == "cotangente":     # ângulo em i, lado jl
            c = cos / np.sqrt(1 - cos**2) / 2
            I += [j, l]
            J += [l, j]
            w += [c, c]
        elif tipo == "valor medio":  # tangente da metade
            t = np.sqrt((1 - cos) / (1 + cos))
            I += [i, i]
            J += [j, l]
            w += [t / r, t / s]
        else:
            I += [i, j]
            J += [j, i]
            w += [np.ones(len(i))] * 2
    n = len(P)
    I, J, w = map(np.concatenate, (I, J, w))
    W = coo_matrix((w, (I, J)), (n, n)).tocsr()
    if tipo == "uniforme":
        W.data[:] = 1
    return W


def contorno(T):
    """Vértices do contorno mais longo, em ordem."""
    lados = {(a, b) for t in np.asarray(T).tolist()
             for a, b in zip(t, t[1:] + t[:1])}
    prox = {a: b for a, b in lados if (b, a) not in lados}
    ciclos = []
    while prox:
        c = [next(iter(prox))]
        while c[-1] in prox:
            c.append(prox.pop(c[-1]))
        ciclos.append(c[:-1])
    return max(ciclos, key=len)


def parametriza(P, T, tipo="valor medio"):
    """Leva a malha a um polígono inscrito no círculo, com
    cada vértice interno na média dos vizinhos."""
    c = contorno(T)
    d = np.linalg.norm(P[c] - np.roll(P[c], 1, 0), axis=1)
    a = 2 * np.pi * np.cumsum(d) / d.sum()
    X = np.zeros((len(P), 2))
    X[c] = np.c_[np.cos(a), np.sin(a)]
    W = pesos(P, T, tipo)
    L = diags(np.asarray(W.sum(axis=1)).ravel()) - W
    m = np.setdiff1d(np.arange(len(P)), c)
    L = L.tocsr()[m]
    X[m] = spsolve(L[:, m].tocsc(), -(L[:, c] @ X[c]))
    return X


def distorcao(P, T, X):
    """Valores singulares da aplicação do plano na
    superfície, em cada triângulo."""
    A = P[T[:, 1:]] - P[T[:, :1]]
    B = X[T[:, 1:]] - X[T[:, :1]]
    return np.linalg.svd(np.linalg.solve(B, A),
                         compute_uv=False)
