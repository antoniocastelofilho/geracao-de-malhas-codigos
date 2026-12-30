"""Testes do capítulo de adaptação: python -m pytest testes"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import numpy as np
from adapta import (area, bissecta, estima, gradiente, hessiana, lados,
                    marca, metrica, resolve)
from mate import Mate


def quadrado(n):
    s = np.linspace(0, 1, n + 1)
    P = np.stack(np.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2)
    i = np.arange((n + 1)**2).reshape(n + 1, n + 1)
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1],
                                      i[1:, 1:], i[:-1, 1:]))
    return P, np.r_[np.c_[c, a, b], np.c_[a, c, d]]


def u(X):
    return np.sin(np.pi * X[..., 0]) * np.sin(np.pi * X[..., 1])


def f(X):
    return 2 * np.pi**2 * u(X)


def test_bissecta_conforme():
    P, T = quadrado(2)
    g = np.random.default_rng(3)
    for _ in range(25):
        P, T = bissecta(P, T, g.choice(len(T), 3, replace=False))
        assert np.isclose(area(P, T).sum(), 1) and (area(P, T) > 0).all()
        assert Mate(T).confere()[3:] == (1, 1, [])
        assert len(np.unique(P, axis=0)) == len(P)
        E, V = lados(T)
        b = P[E[V[:, 1] < 0]]
        assert (np.isin(b, (0, 1)).all(1).any(1)).all()


def test_formas():
    P, T = np.array([(0, 0), (1, 0), (.68, .62)]), np.array([[0, 1, 2]])
    F = set()
    for _ in range(8):
        X = P[T]
        l = np.sort(np.linalg.norm(X - np.roll(X, 1, 1), axis=2), 1)
        F |= {tuple(q) for q in np.round(l / l[:, 2:], 6)}
        P, T = bissecta(P, T, range(len(T)))
    assert len(F) == 4


def test_resolve_e_estima():
    e, h = [], []
    for n in (8, 16, 32):
        P, T = quadrado(n)
        U, b = resolve(P, T, f)
        e.append((np.pi**2 / 2 - b @ U)**.5)
        h.append(estima(P, T, U, f).sum()**.5)
    assert 1.9 < e[1] / e[2] < 2.1
    q = np.array(h) / e
    assert q.max() / q.min() < 1.1


def test_linear_exata():
    P, T = quadrado(5)
    g = lambda X: 2 * X[..., 0] - X[..., 1] + 1
    U, _ = resolve(P, T, lambda X: 0 * X[..., 0], g)
    assert np.allclose(U, g(P))
    assert np.allclose(gradiente(P, T, U), (2, -1))
    assert estima(P, T, U, lambda X: 0 * X[..., 0]).sum() < 1e-20


def test_marca():
    eta = np.array([1, 5, 2, 2.])
    assert marca(eta, .5).tolist() == [1]
    assert len(marca(eta, .65)) == 2


def test_hessiana_metrica():
    P, T = quadrado(6)
    x, y = P.T
    H = hessiana(P, T, 3 * x * x + x * y - y * y + x)
    assert np.allclose(H, [[6, 1], [1, -2]])
    M = metrica(np.diag([4., -100.]), .25, .01, 10)
    assert np.allclose(M, np.diag([4, 100]))
