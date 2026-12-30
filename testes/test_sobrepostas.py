"""Testes do capítulo de malhas sobrepostas: python -m pytest testes"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import numpy as np
import pytest
from chimera import Chimera, acha, casca, distancia, passo


def fundo(n):
    s = np.linspace(-1, 1, n + 1)
    return np.stack(np.meshgrid(s, s, indexing="ij"), -1)


def disco(c, r, m):
    t = 2 * np.pi * np.arange(m) / m
    return np.array(c) + r * np.stack([np.cos(t), np.sin(t)], -1)


def monta(n, c=(.1, .05), f=2.2, r=.25):
    h = 2 / n
    D = h * 2**.5
    m = int(np.ceil(2 * np.pi * (r + f * D) / h))
    s = np.linspace(0, f * D, int(np.ceil(f * D / h)) + 1)
    return Chimera(fundo(n), [casca(disco(c, r, m), s)], D)


def test_distancia():
    Q = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    P = np.array([(.5, .5), (.5, .1), (2, .5), (2, 2), (-1, 0)])
    assert np.allclose(distancia(Q, P), [-.5, -.1, 1, 2**.5, 1])


def test_acha():
    X = casca(disco((0, 0), .3, 40), np.linspace(0, .4, 6))
    g = np.random.default_rng(1)
    r, t = g.uniform(.31, .69, 200), g.uniform(0, 7, 200)
    P = np.stack([r * np.cos(t), r * np.sin(t)], -1)
    k, w, ok = acha(X, True, P)
    assert ok.all() and (w >= 0).all() and np.allclose(w.sum(1), 1)
    assert np.allclose((w[..., None] * X.reshape(-1, 2)[k]).sum(1), P)


def test_orfaos():
    assert len(monta(32).orfaos) == 0
    ruim = monta(32, f=1.2)
    assert len(ruim.orfaos) > 0
    with pytest.raises(ValueError):
        ruim.resolve(np.ones(len(ruim.P)))


def test_dois_corpos():
    h, m = 1 / 32, 90
    D = h * 2**.5
    s = np.linspace(0, 4 * D, 7)
    for gap, bom in ((4.1 * D, True), (1.5 * D, False)):
        c = .15 + gap / 2
        C = Chimera(fundo(64), [casca(disco((x, 0), .15, m), s)
                                for x in (-c, c)], D)
        assert (len(C.orfaos) == 0) == bom


def test_constante_e_ordem():
    e = []
    for n in (16, 32, 64):
        C = monta(n)
        z = C.estado != 0
        assert abs(C.resolve(np.ones(len(C.P))) - 1)[z].max() < 1e-10
        u = np.exp(C.P.sum(1))
        e.append(abs(C.resolve(u, 2 * u) - u)[z].max())
    assert e[0] / e[2] > 10


def test_passo_constante():
    A = monta(32, (-.1, 0))
    u = np.where(A.estado == 0, np.nan, 1.0)
    for k in range(1, 6):
        B = monta(32, (-.1 + .03 * k, .01 * k))
        u = passo(A, u, B, .1, 0, np.ones(len(u)))
        A = B
        assert abs(u - 1)[B.estado != 0].max() < 1e-10
