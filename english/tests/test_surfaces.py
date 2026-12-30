import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "python"))
import math
import numpy as np
from bspline import point, insert_knot, patch, metric
from nurbs import (homogeneous, nurbs, derivative, tangents,
                   circle, revolution)
from tutte import weights, contour, parametrize_disk, distortion
from spherical import spherical, solids, solid_angle
from remesh2 import remesh2


def test_bezier_and_insertion():
    B = np.array([(0, 0), (1, 3), (3, 3), (4, 0.)])
    U = [0] * 4 + [1] * 4
    for u in (0, .3, 1):
        c = [math.comb(3, i) * u**i * (1 - u)**(3 - i)
             for i in range(4)]
        assert np.allclose(point(U, 3, B, u), c @ B)
    V, C = insert_knot(U, 3, B, .4)
    V, C = insert_knot(V, 3, C, .4)
    V, C = insert_knot(V, 3, C, .4)
    for u in np.linspace(0, 1, 21):
        assert np.allclose(point(U, 3, B, u), point(V, 3, C, u))
    assert np.allclose(C[3], point(U, 3, B, .4))


def test_circle():
    U, B, w = circle()
    H = homogeneous(B, w)
    for u in np.linspace(0, 4, 50):
        assert abs(np.linalg.norm(nurbs(U, 2, H, u)) - 1) < 1e-14


def test_derivative_and_revolution():
    U, B = [0, 0, 0, 0, 1, 2, 2, 2, 2], np.array(
        [(0, 0), (1, 2), (2, 2), (3, -1), (4, 0.)])
    V, D = derivative(U, 3, B)
    for u in (.3, .9, 1.4):
        d = (point(U, 3, B, u + 1e-6)
             - point(U, 3, B, u - 1e-6)) / 2e-6
        assert np.allclose(point(V, 2, D, u), d, atol=1e-7)
    # half circumference that turns: exact sphere
    c = math.sqrt(.5)
    R = np.array([(0, -1), (1, -1), (1, 0), (1, 1), (0, 1.)])
    H = revolution(R, [1, c, 1, c, 1])
    U, V = circle()[0], [0, 0, 0, 1, 1, 2, 2, 2]
    for u in (.2, 1.5, 3.9):
        for v in (.1, .8, 1.6):
            s, a, b = tangents(U, 2, V, 2, H, u, v)
            assert abs(np.linalg.norm(s) - 1) < 1e-14
            assert max(abs(s @ a), abs(s @ b), abs(a @ b)) < 1e-13
            e = 1e-6
            f = lambda u, v: tangents(U, 2, V, 2, H, u, v)[0]
            assert np.allclose((f(u + e, v) - f(u - e, v)) / 2 / e,
                               a, atol=1e-7)
            assert np.allclose((f(u, v + e) - f(u, v - e)) / 2 / e,
                               b, atol=1e-7)


def grid(n):
    k = lambda i, j: j * (n + 1) + i
    X = np.array([(i / n, j / n) for j in range(n + 1)
                  for i in range(n + 1)])
    T = [t for j in range(n) for i in range(n) for t in (
        (k(i, j), k(i + 1, j), k(i + 1, j + 1)),
        (k(i, j), k(i + 1, j + 1), k(i, j + 1)))]
    return X, np.array(T)


def test_metric_and_remesh():
    U, V = [0, 0, 1, 1], [0, 0, 1, 1]
    B = np.array([[(0, 0, 0), (0, 1, 0)], [(3, 0, 0), (3, 1, 0.)]])
    s = lambda u, v: patch(U, 1, V, 1, B, u, v)
    M = metric(s, lambda x: .25)
    assert np.allclose(M((.5, .5)), [[144, 0], [0, 16]])
    X, T = remesh2(*grid(4), M)
    E = X[T[:, 1:]] - X[T[:, :1]]
    A = np.linalg.det(E)
    assert A.min() > 0 and abs(A.sum() - 2) < 1e-12
    l = np.linalg.norm((X[T] - X[np.roll(T, 1, 1)]) * (3, 1), axis=2)
    assert l.max() < .45 and l.min() > .1


def test_parametrization():
    X, T = grid(6)
    P = np.c_[X, np.sin(3 * X[:, 0]) * X[:, 1]]
    assert len(contour(T)) == 24
    for k in ("uniform", "mean value"):
        Y = parametrize_disk(P, T, k)
        assert np.linalg.det(Y[T[:, 1:]] - Y[T[:, :1]]).min() > 0
    # linear precision: in a plane mesh, x is an average of its neighbors
    for k in ("cotangent", "mean value"):
        W = weights(X, T, k)
        d = np.asarray(W.sum(axis=1)).ravel()
        m = np.setdiff1d(np.arange(len(X)), contour(T))
        assert np.allclose((W @ X)[m], d[m, None] * X[m])
    assert np.allclose(distortion(X, T, X), 1)


def test_sphere():
    P = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0),
                  (0, 0, 3), (0, 0, -1.)])
    T = np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4),
                  (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)])
    U = spherical(P, T, 100)
    assert solids(U, T).min() > 0
    assert abs(solid_angle(U, T) - 4 * math.pi) < 1e-10
