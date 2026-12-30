import math


def circuncentro(a, b, c):
    """Centro do círculo que passa por a, b, c."""
    u, v = b[0]-a[0], b[1]-a[1]
    z, w = c[0]-a[0], c[1]-a[1]
    p, q, d = u*u + v*v, z*z + w*w, 2 * (u*w - v*z)
    return a[0] + (w*p - v*q) / d, a[1] + (u*q - z*p) / d


def dentro(p, contorno):
    """O ponto p está na região limitada pelos segmentos
    dados? Conta os cruzamentos com a semirreta que sai
    para a direita."""
    n = 0
    for (a, b), (c, d) in contorno:
        if (b > p[1]) != (d > p[1]):
            n += p[0] < a + (p[1] - b) * (c - a) / (d - b)
    return n % 2 == 1


def centro(P, t):
    """Baricentro do triângulo t."""
    return tuple(math.fsum(P[i][m] for i in t) / 3
                 for m in (0, 1))
