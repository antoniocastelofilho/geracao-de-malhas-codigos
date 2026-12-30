"""Implicit surfaces used in Volume 2."""
import numpy as np

def unite(f, g, k=.18):
    """Smooth union: equals min(f, g) away from the junction."""
    t = np.clip(.5 + .5*(g - f)/k, 0, 1)
    return g*(1 - t) + f*t - k*t*(1 - t)

def ring(x, c, R, r): return np.hypot(np.hypot(x[:, 0] - c, x[:, 1]) - R, x[:, 2]) - r

def rod(x):
    """Connecting rod: two rings joined by a bar. Negative inside. Surface of genus 2."""
    x = np.atleast_2d(x); b = np.stack([x[:, 0] - np.clip(x[:, 0], -.30, .62), x[:, 1], x[:, 2]], 1)
    return unite(unite(ring(x, -.85, .45, .17), ring(x, .95, .28, .13)), np.linalg.norm(b, axis=1) - .12)

BOX = (-1.62, -.81, -.31), (3.12, 1.62, .62)          # corner and sides
sphere = lambda x: np.linalg.norm(np.atleast_2d(x), axis=1) - 1
quartic = lambda x: np.sum(x**4, 1) - np.sum(x**2, 1) + .4      # genus 5
def test_sphere(): return (-1.305,)*3, 2.61
