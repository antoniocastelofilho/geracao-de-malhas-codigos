"""Testes do capítulo de malhas algébricas: python -m pytest testes"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import numpy as np
from collections import Counter
from algebrica import tfi, tfi3, estica, acha_beta, cantos
from blocos import classes, malha_blocos


def test_tfi_contorno_e_precisao():
    f = lambda x, y: np.stack([x + .2 * np.sin(3 * y) + x * y**2,
                               y + x**3 - x * np.cos(y)], -1)
    x, y = np.linspace(0, 1, 9), np.linspace(0, 1, 7)
    Y = f(x[:, None], y[None])
    X = tfi(Y[:, 0], Y[:, -1], Y[0], Y[-1])
    assert np.allclose(X[[0, -1]], Y[[0, -1]])
    assert np.allclose(X[:, [0, -1]], Y[:, [0, -1]])
    assert np.allclose(X, Y)          # linear em x ou em y, por parcela


def test_tfi3():
    i, j, k = np.meshgrid(*[np.linspace(0, 1, n) for n in (4, 5, 6)], indexing="ij")
    Y = np.stack([i + j * k**2, j - i * np.sin(k), k + i**2 * j], -1)
    assert np.allclose(tfi3(Y), Y)


def test_beta():
    b = acha_beta(24, .003)
    assert abs(estica(24, b)[1] - .003) < 1e-10


def disco():
    c = np.sqrt(.5)
    s = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    V = np.r_[.45 * s, c * s]
    B = [(0, 1, 2, 3)] + [(4 + k, 4 + (k + 1) % 4, (k + 1) % 4, k) for k in range(4)]
    A = {}
    for k in range(4):
        a = np.pi * (1.25 + k / 2)
        A[4 + k, 4 + (k + 1) % 4] = lambda t, a=a: (
            np.cos(a + t * np.pi / 2), np.sin(a + t * np.pi / 2))
    return V, B, A


def test_disco_cinco_blocos():
    V, B, A = disco()
    c = classes(B)
    assert len(set(c.values())) == 3
    P, Q = malha_blocos(V, B, [8, 6, 5], A)
    assert cantos(P, Q).min() > 0
    X = P[Q]; Y = np.roll(X, -1, 1)
    area = (X[..., 0] * Y[..., 1] - X[..., 1] * Y[..., 0]).sum() / 2
    lados = Counter(frozenset((q[k - 1], q[k])) for q in Q.tolist() for k in range(4))
    assert max(lados.values()) == 2
    borda = [v for e, m in lados.items() if m == 1 for v in e]
    assert np.allclose(np.hypot(*P[borda].T), 1)
    grau = Counter(v for e in lados for v in e)
    b = set(borda)
    soma = sum((3 if v in b else 4) - g for v, g in grau.items())
    assert soma == 4 and 2.9 < area < np.pi
