"""Superfícies implícitas usadas no Volume 2."""
import numpy as np

def une(f, g, k=.18):
    """União suave: vale min(f, g) longe do encontro."""
    t = np.clip(.5 + .5*(g - f)/k, 0, 1)
    return g*(1 - t) + f*t - k*t*(1 - t)

def anel(x, c, R, r): return np.hypot(np.hypot(x[:, 0] - c, x[:, 1]) - R, x[:, 2]) - r

def biela(x):
    """Biela: dois anéis ligados por uma barra. Negativa dentro. Superfície de gênero 2."""
    x = np.atleast_2d(x); b = np.stack([x[:, 0] - np.clip(x[:, 0], -.30, .62), x[:, 1], x[:, 2]], 1)
    return une(une(anel(x, -.85, .45, .17), anel(x, .95, .28, .13)), np.linalg.norm(b, axis=1) - .12)

CAIXA = (-1.62, -.81, -.31), (3.12, 1.62, .62)          # canto e lados
esfera = lambda x: np.linalg.norm(np.atleast_2d(x), axis=1) - 1
quartica = lambda x: np.sum(x**4, 1) - np.sum(x**2, 1) + .4      # gênero 5
def esfera_dos_testes(): return (-1.305,)*3, 2.61
