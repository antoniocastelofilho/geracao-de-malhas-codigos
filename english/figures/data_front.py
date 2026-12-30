"""Wing profile with layers of quadrilaterals (chapter on the advancing front)."""
import math
import numpy as np

def profile(n=60, t=.12):
    """Points of the symmetric four-digit NACA profile, with closed trailing edge, counterclockwise."""
    x = .5*(1 - np.cos(np.pi*np.arange(n+1)/n))
    y = 5*t*(.2969*np.sqrt(x) - .126*x - .3516*x**2 + .2843*x**3 - .1036*x**4)
    y[-1] = 0
    return np.r_[np.c_[x[::-1], y[::-1]], np.c_[x[1:-1], -y[1:-1]]]      # trailing edge, upper side, leading edge, lower side

def layers(X, first=.0015, ratio=1.35, m=9):
    """Rings of points shifted along the normal, with thicknesses in geometric progression."""
    d = np.roll(X, -1, 0) - X; n = np.c_[d[:, 1], -d[:, 0]]; n /= np.linalg.norm(n, axis=1)[:, None]
    N = n + np.roll(n, 1, 0); N /= np.linalg.norm(N, axis=1)[:, None]
    for _ in range(4): N = .5*N + .25*(np.roll(N, 1, 0) + np.roll(N, -1, 0)); N /= np.linalg.norm(N, axis=1)[:, None]
    e = np.cumsum([first*ratio**k for k in range(m)])
    return [X] + [X + s*N for s in e]
