"""Testes do capítulo de equações diferenciais: python -m pytest testes"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import numpy as np
from algebrica import tfi, cantos
from eliptica import aneis, winslow


def quads(X):
    m, n = X.shape[:2]
    I = np.arange(m * n).reshape(m, n)
    return X.reshape(-1, 2), np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)


def curvas(n):
    s = np.linspace(0, 1, n + 1)
    k = np.sin(np.pi * s)**2
    return (np.c_[s, 1.1 * k], np.c_[s, 1 + .5 * k],
            np.c_[-.4 * k, s], np.c_[1 + .4 * k, s])


def test_aneis():
    X, Q = quads(np.zeros((5, 4, 2)))
    A, E = aneis(Q)
    assert len(A) == 6 and not E
    assert all(len(set(a)) == 9 for a in A.tolist())


def test_afim_e_conforme():
    i, j = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 8), indexing="ij")
    X, Q = quads(np.stack([2 * i + j, 3 * j - i], -1))
    assert np.allclose(winslow(X, Q)[0], X)
    e = []
    for n in (8, 16, 32):
        i, j = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")
        X, Q = quads(np.stack([np.exp(i) * np.cos(j), np.exp(i) * np.sin(j)], -1))
        e.append(abs(winslow(X, Q)[0] - X).max())
    assert e[0] / e[1] > 3.5 and e[1] / e[2] > 3.5


def test_desdobra():
    X, Q = quads(tfi(*curvas(20)))
    assert (cantos(X, Q).min(1) <= 0).sum() == 42
    Y, k = winslow(X, Q)
    assert k < 200 and cantos(Y, Q).min() > 0


def test_controle_de_uma_variavel():
    """Com Q constante, a grade é uma harmônica com eta trocado."""
    c, n = -2., 40
    s = np.linspace(0, 1, n + 1)
    f = np.expm1(-c * s) / np.expm1(-c)
    i, j = np.meshgrid(s, f, indexing="ij")
    X, Q = quads(np.stack([np.exp(i) * np.cos(j), np.exp(i) * np.sin(j)], -1))
    Y, _ = winslow(X, Q, q=np.where(True, 0, 0))
    # na direção "norte" do anel, a ordem dos eixos depende do quadrilátero:
    A, _ = aneis(Q)
    leste = (A[:, 1] - A[:, 0])
    p = np.where(abs(leste) == 1, np.sign(leste) * c / n, 0)
    norte = (A[:, 3] - A[:, 0])
    q = np.where(abs(norte) == 1, np.sign(norte) * c / n, 0)
    Z, _ = winslow(X, Q, p, q)
    assert abs(Z - X).max() < 2e-4 < abs(Y - X).max()
