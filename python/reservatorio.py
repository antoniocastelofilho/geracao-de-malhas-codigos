import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from laplace import laplaciano


def bernoulli(x):
    """x / (exp(x) - 1), com o valor 1 em zero."""
    y = np.where(np.abs(x) < 1e-6, 1.0, x)
    return np.where(np.abs(x) < 1e-6, 1 - x / 2,
                    y / np.expm1(y))


def volumes(P, T, h):
    """Água que cabe a cada vértice: um terço da de cada
    triângulo em volta."""
    u, v = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    A = (u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]) / 2
    V = A * h[T].mean(1) / 3
    return np.bincount(T.ravel(), np.repeat(V, 3), len(P))


class Reservatorio:
    """Transporte na água de profundidade h. entra e sai:
    vazão em cada vértice; D: difusão. Os pesos dos lados
    não podem ser menores que o último número."""

    def __init__(self, P, T, h, entra, sai, D, menor=1e-3):
        n = len(P)
        self.V, self.sai = volumes(P, T, h), sai
        S = laplaciano(P, T)[0].tocoo()
        k = S.row != S.col
        i, j = S.row[k], S.col[k]
        g = np.maximum(-S.data[k], menor) * (h[i] + h[j]) / 2
        G = coo_matrix((g, (i, j)), (n, n))
        L = diags(np.asarray(G.sum(1)).ravel()) - G
        b = entra - sai
        self.fi = np.zeros(n)
        self.fi[1:] = splu(L.tocsc()[1:, 1:]).solve(b[1:])
        q = g * (self.fi[i] - self.fi[j])      # de i para j
        d = D * g
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(g > 0, (self.fi[i] - self.fi[j]) / D,
                         0.0)
        vai, vem = d * bernoulli(-p), d * bernoulli(p)
        self.q = coo_matrix((q, (i, j)), (n, n)).tocsr()
        self.M = (coo_matrix((-vem, (i, j)), (n, n)) + diags(
            np.bincount(i, vai, n) + sai)).tocsc()

    def concentra(self, fonte, k=0.0):
        """Concentração em cada vértice, com a fonte dada e
        decaimento à taxa k."""
        A = self.M + k * diags(self.V)
        return splu(A.tocsc()).solve(fonte)

    def idade(self):
        """Há quanto tempo a água de cada lugar chegou."""
        return self.concentra(self.V)

    def influencia(self, peso, k=0.0):
        """Quanto cada vértice de fonte contribui para a
        média da concentração com os pesos dados."""
        A = (self.M + k * diags(self.V)).T
        return splu(A.tocsc()).solve(peso)


def escolhe(g, fonte, area, meta):
    """Fração a limpar em cada vértice para reduzir de meta
    a soma de g * fonte, com a menor área."""
    ganho = g * fonte
    x, falta = np.zeros(len(g)), meta
    for i in np.argsort(-ganho / area):
        if falta <= 0 or ganho[i] <= 0:
            break
        x[i] = min(1.0, falta / ganho[i])
        falta -= x[i] * ganho[i]
    return x
