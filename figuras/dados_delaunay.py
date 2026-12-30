"""Vale inventado do capítulo de triangulações de Delaunay: cota do terreno, levantamento e triangulação por varredura."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from orient import orient

NIVEL = 60.0                                        # cota da água, em metros
eixo = lambda x: 1.0 + .32*np.sin(2.2*x + .4) + .08*np.sin(5.1*x)      # leito do rio (km)

def cota(X):
    """Cota do terreno, em metros; X em km, em [0, 4] x [0, 2]."""
    x, y = np.asarray(X).T
    d = np.abs(y - eixo(x)) / np.sqrt(1 + (.704*np.cos(2.2*x+.4) + .408*np.cos(5.1*x))**2)
    vale = 100 * (1 - np.exp(-(d/.42)**1.5))
    return 22 - 2.5*x + vale + 5*np.sin(3*x + 1)*np.sin(4*y) * (1 - np.exp(-(d/.3)**2))

def secoes(m=13, n=15, semente=2):
    """Levantamento em m seções transversais, com n pontos cada uma. O barco não anda
    em linha reta: há um desvio ao acaso, menos na borda da região."""
    r = np.random.default_rng(semente); P = []
    for i in range(m):
        for j in range(n):
            dx, dy = r.uniform(-.02, .02), r.uniform(-.03, .03)
            P.append((4*i/(m-1) + dx*(0 < i < m-1)*(0 < j < n-1), 2*j/(n-1) + dy*(0 < j < n-1)))
    return P

def leito(k, a=0., b=4.):
    x = np.linspace(a, b, k); return [(float(s), float(eixo(s))) for s in x]

def varredura(P):
    """Triangula ligando cada ponto, da esquerda para a direita, aos que ele vê do fecho."""
    o = sorted(range(len(P)), key=lambda i: P[i])
    k = next(k for k in range(2, len(P)) if orient(P[o[0]], P[o[1]], P[o[k]]))
    base = o[:k] if orient(P[o[0]], P[o[1]], P[o[k]]) > 0 else o[k-1::-1]
    T = [(a, b, o[k]) for a, b in zip(base, base[1:])]; h = base + [o[k]]
    for i in o[k+1:]:
        m = len(h); v = [orient(P[h[j]], P[h[(j+1) % m]], P[i]) < 0 for j in range(m)]
        s = next(j for j in range(m) if v[j] and not v[j-1]); q = 0
        while v[(s+q) % m]:
            T.append((h[(s+q+1) % m], h[(s+q) % m], i)); q += 1
        h = [h[(s+q+j) % m] for j in range(m-q+1)] + [i]
    return np.array(T)
