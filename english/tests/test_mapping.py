"""Tests for the chapter on coordinate transformation: python -m pytest tests"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import numpy as np
from mapping import metrics, solve_system, joukowski, stream


def sector(n):
    s = np.linspace(0, 1, n + 1)
    r, a = np.meshgrid(1 + s, np.pi / 2 * (s + .15 * np.sin(np.pi * s)), indexing="ij")
    a = a + .2 * (r - 1) * (2 - r)
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def test_affine_metrics():
    i, j = np.meshgrid(range(5), range(4), indexing="ij")
    X = np.stack([2 * i + j, 3 * j], -1).astype(float)
    J, a, b, c = metrics(X)
    assert np.allclose(J, 6) and np.allclose(a, 4)
    assert np.allclose(b, 2) and np.allclose(c, 10)


def test_order_two():
    e = []
    for n in (16, 32, 64):
        X = sector(n)
        x, y = X[..., 0], X[..., 1]
        u = np.exp(x) * np.sin(y) + x**2 * y
        f = (2 * y)[1:-1, 1:-1]
        U = u.copy(); U[1:-1, 1:-1] = 0
        e.append(abs(solve_system(X, U, f) - u).max())
    assert e[0] / e[1] > 3.5 and e[1] / e[2] > 3.6


def test_flow():
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    z = np.exp(1j * t)
    assert np.ptp(stream(joukowski(z))) < 1e-12
    x = 3 * z
    h = 1e-3
    lap = (stream(x + h) + stream(x - h) + stream(x + 1j * h)
           + stream(x - 1j * h) - 4 * stream(x)) / h**2
    assert abs(lap).max() < 1e-6 * 100


def test_exact_on_linear_functions():
    g = np.random.default_rng(3)
    i, j = np.meshgrid(range(9), range(8), indexing="ij")
    X = np.stack([i, j], -1) + g.uniform(-.2, .2, (9, 8, 2))
    u = 1 + 2 * X[..., 0] - 3 * X[..., 1]
    U = u.copy(); U[1:-1, 1:-1] = 0
    assert abs(solve_system(X, U) - u).max() < 1e-12
