import math
import numpy as np
from bspline import point


def homogeneous(B, w):
    """Joins the weights to the points: (w b, w)."""
    w = np.asarray(w, float)[..., None]
    return np.concatenate([w * B, w], axis=-1)


def nurbs(U, p, H, u):
    """Point of the rational curve, with H = homogeneous(B,
    w)."""
    q = point(U, p, H, u)
    return q[..., :-1] / q[..., -1:]


def derivative(U, p, H):
    """Knots and control points of the derivative of the
    B-spline."""
    U, H = np.asarray(U, float), np.asarray(H, float)
    n = len(H)
    d = U[p + 1:n + p] - U[1:n]
    d = d.reshape((-1,) + (1,) * (H.ndim - 1))
    return U[1:-1], p * np.diff(H, axis=0) / d


def tangents(U, p, V, q, H, u, v):
    """Point and derivatives s_u and s_v of a NURBS patch
    with homogeneous points H[i, j]."""
    Uu, Hu = derivative(U, p, H)
    Vv, Hv = derivative(V, q, np.swapaxes(H, 0, 1))
    A = point(V, q, point(U, p, H, u), v)
    Au = point(V, q, point(Uu, p - 1, Hu, u), v)
    Av = point(U, p, point(Vv, q - 1, Hv, v), u)
    s = A[:-1] / A[-1]
    return s, *((D[:-1] - D[-1] * s) / A[-1]
                for D in (Au, Av))


def circle():
    """Knots, points and weights of the unit circle."""
    B = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0),
         (-1, -1), (0, -1), (1, -1), (1, 0)]
    c = math.sqrt(2) / 2
    U = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]
    return U, np.array(B, float), np.array([1, c] * 4 + [1])


def revolution(R, w):
    """Homogeneous points H[j, i] of the surface that the
    profile with points R[i] = (radius, height) and
    weights w[i] describes when it turns about the z
    axis."""
    _, C, c = circle()
    B = [[(r * x, r * y, z) for r, z in R] for x, y in C]
    return homogeneous(np.array(B), np.outer(c, w))
