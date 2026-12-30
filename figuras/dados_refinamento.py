"""Lago do capítulo de refinamento de Delaunay: contorno da água na cota 60 no vale do capítulo de triangulações de Delaunay, com uma ilha inventada."""
import numpy as np
from dados_delaunay import cota, eixo, NIVEL

ILHA = (1.36, .97, .13, .06, -.35)                    # centro, semieixos e inclinação (km)

def margem(x, lado):
    """Ordenada da margem na abscissa x, por bissecção a partir do leito."""
    a, b = float(eixo(x)), 2.0 if lado > 0 else 0.0
    for _ in range(50):
        m = (a + b)/2
        if cota([(x, m)])[0] < NIVEL: a = m
        else: b = m
    return a

def lago(n=30, k=12):
    """Pontos e segmentos do contorno, com a água à esquerda: margens com n+1 pontos e ilha com k."""
    x = np.linspace(.42, 3.55, n+1)
    P = [(float(s), margem(s, -1)) for s in x] + [(float(s), margem(s, 1)) for s in x[::-1]]
    m = len(P); S = [(i, (i+1) % m) for i in range(m)]
    c, d, a, b, th = ILHA; t = -np.arange(k)*2*np.pi/k
    u, v = a*np.cos(t), b*np.sin(t)
    P += [(float(p), float(q)) for p, q in zip(c + u*np.cos(th) - v*np.sin(th), d + u*np.sin(th) + v*np.cos(th))]
    S += [(m+i, m+(i+1) % k) for i in range(k)]
    return P, S
