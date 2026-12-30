"""Perfil de asa com camadas de quadriláteros (capítulo de avanço de fronteira)."""
import math
import numpy as np

def perfil(n=60, t=.12):
    """Pontos do perfil NACA de quatro dígitos simétrico, com o bordo de fuga fechado, em sentido anti-horário."""
    x = .5*(1 - np.cos(np.pi*np.arange(n+1)/n))
    y = 5*t*(.2969*np.sqrt(x) - .126*x - .3516*x**2 + .2843*x**3 - .1036*x**4)
    y[-1] = 0
    return np.r_[np.c_[x[::-1], y[::-1]], np.c_[x[1:-1], -y[1:-1]]]      # fuga, extradorso, ataque, intradorso

def camadas(X, primeira=.0015, razao=1.35, m=9):
    """Anéis de pontos deslocados na direção normal, com espessuras em progressão geométrica."""
    d = np.roll(X, -1, 0) - X; n = np.c_[d[:, 1], -d[:, 0]]; n /= np.linalg.norm(n, axis=1)[:, None]
    N = n + np.roll(n, 1, 0); N /= np.linalg.norm(N, axis=1)[:, None]
    for _ in range(4): N = .5*N + .25*(np.roll(N, 1, 0) + np.roll(N, -1, 0)); N /= np.linalg.norm(N, axis=1)[:, None]
    e = np.cumsum([primeira*razao**k for k in range(m)])
    return [X] + [X + s*N for s in e]
