import math
import numpy as np
from bspline import ponto


def homogeneos(B, w):
    """Junta os pesos aos pontos: (w b, w)."""
    w = np.asarray(w, float)[..., None]
    return np.concatenate([w * B, w], axis=-1)


def nurbs(U, p, H, u):
    """Ponto da curva racional, com H = homogeneos(B, w)."""
    q = ponto(U, p, H, u)
    return q[..., :-1] / q[..., -1:]


def derivada(U, p, H):
    """Nós e pontos de controle da derivada da B-spline."""
    U, H = np.asarray(U, float), np.asarray(H, float)
    n = len(H)
    d = U[p + 1:n + p] - U[1:n]
    d = d.reshape((-1,) + (1,) * (H.ndim - 1))
    return U[1:-1], p * np.diff(H, axis=0) / d


def tangentes(U, p, V, q, H, u, v):
    """Ponto e derivadas s_u e s_v de um retalho NURBS com
    pontos homogêneos H[i, j]."""
    Uu, Hu = derivada(U, p, H)
    Vv, Hv = derivada(V, q, np.swapaxes(H, 0, 1))
    A = ponto(V, q, ponto(U, p, H, u), v)
    Au = ponto(V, q, ponto(Uu, p - 1, Hu, u), v)
    Av = ponto(U, p, ponto(Vv, q - 1, Hv, v), u)
    s = A[:-1] / A[-1]
    return s, *((D[:-1] - D[-1] * s) / A[-1]
                for D in (Au, Av))


def circulo():
    """Nós, pontos e pesos do círculo unitário."""
    B = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0),
         (-1, -1), (0, -1), (1, -1), (1, 0)]
    c = math.sqrt(2) / 2
    U = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]
    return U, np.array(B, float), np.array([1, c] * 4 + [1])


def revolucao(R, w):
    """Pontos homogêneos H[j, i] da superfície que o perfil
    de pontos R[i] = (raio, altura) e pesos w[i] descreve
    ao girar em torno do eixo z."""
    _, C, c = circulo()
    B = [[(r * x, r * y, z) for r, z in R] for x, y in C]
    return homogeneos(np.array(B), np.outer(c, w))
