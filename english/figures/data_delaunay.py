"""Invented valley of the chapter on Delaunay triangulations: terrain elevation, survey and sweep
triangulation."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from orient import orient

LEVEL = 60.0                                        # water elevation, in meters
axis = lambda x: 1.0 + .32*np.sin(2.2*x + .4) + .08*np.sin(5.1*x)      # riverbed (km)

def elevation(X):
    """Terrain elevation, in meters; X in km, in [0, 4] x [0, 2]."""
    x, y = np.asarray(X).T
    d = np.abs(y - axis(x)) / np.sqrt(1 + (.704*np.cos(2.2*x+.4) + .408*np.cos(5.1*x))**2)
    holds = 100 * (1 - np.exp(-(d/.42)**1.5))
    return 22 - 2.5*x + holds + 5*np.sin(3*x + 1)*np.sin(4*y) * (1 - np.exp(-(d/.3)**2))

def sections(m=13, n=15, seed=2):
    """Survey in m cross sections, with n points each. The boat does not move in a straight line: there is a
    random deviation, except on the border of the region."""
    r = np.random.default_rng(seed); P = []
    for i in range(m):
        for j in range(n):
            dx, dy = r.uniform(-.02, .02), r.uniform(-.03, .03)
            P.append((4*i/(m-1) + dx*(0 < i < m-1)*(0 < j < n-1), 2*j/(n-1) + dy*(0 < j < n-1)))
    return P

def riverbed(k, a=0., b=4.):
    x = np.linspace(a, b, k); return [(float(s), float(axis(s))) for s in x]

def sweep(P):
    """Triangulates by joining each point, from left to right, to the ones it sees on the hull."""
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
