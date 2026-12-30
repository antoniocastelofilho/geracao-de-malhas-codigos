"""Testes do capítulo de estruturas de dados e qualidade: python -m pytest testes"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import numpy as np
import pytest
from mate import Mate
from mate3 import Mate3, FACES
from forma import angulos, nota, raios


def test_mista():
    C = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8), (4, 8, 7)]
    M = Mate(C)
    assert M.confere() == (9, 13, 5, 1, 1, [])
    D = M.leques()
    L, f = D[4][0]
    assert f and len(L) == 5
    assert all(M.orig[h] == 4 for h in L)
    for a, b in zip(L, L[1:] + L[:1]):      # vizinhas têm um lado comum
        assert M.mate[M.ant[a]] == b
    L, f = D[1][0]
    assert not f and M.cel[L].tolist() == [1, 0]


def test_defeitos():
    M = Mate([(0, 1, 2), (0, 3, 4)])
    assert M.confere()[-1] == [0]
    with pytest.raises(ValueError):
        Mate([(0, 1, 2), (0, 1, 3)])


def toro(m, n):
    v = lambda i, j: (i % m) * n + j % n
    return [(v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1))
            for i in range(m) for j in range(n)]


def test_toro_e_anel():
    assert Mate(toro(5, 4)).confere() == (20, 40, 20, 0, 0, [])
    n = 6
    A = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    assert Mate(A).confere()[3:] == (0, 2, [])


def test_faces_fecham():
    for k, F in FACES.items():
        assert Mate([list(f) for f in F]).confere()[3:] == (2, 0, [])


def test_volume_misto():
    # cubo, pirâmide em cima, prisma ao lado e um tetraedro na pirâmide
    X = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
                  (.5, .5, 1.7), (2, 0, .5), (2, 1, .5), (1.6, .5, 1.5)])
    C = [(0, 1, 2, 3, 4, 5, 6, 7), (4, 5, 6, 7, 8), (5, 6, 8, 11), (1, 5, 9, 2, 6, 10)]
    if np.linalg.det(X[[6, 8, 11]] - X[5]) < 0:
        C[2] = (6, 5, 8, 11)
    M = Mate3(C)
    for i, c in enumerate(C):               # faces apontam para fora
        for h in range(M.ini[i], M.ini[i + 1]):
            Y = X[M.face[h]]
            n = np.cross(Y[1] - Y[0], Y[2] - Y[0])
            assert n @ (Y.mean(0) - X[list(c)].mean(0)) > 0
    assert sum(m >= 0 for m in M.mate) == 6
    assert M.estrela(6, 0) == {0, 1, 2, 3} and M.estrela(0, 0) == {0}
    L, volta = M.em_volta(5, 6, 0)
    assert not volta and L in ([2, 1, 0, 3], [3, 0, 1, 2])


def test_volta_completa():
    n = 5                                   # tetraedros em volta de um eixo
    C = [(0, 1, 2 + i, 2 + (i + 1) % n) for i in range(n)]
    L, volta = Mate3(C).em_volta(0, 1, 0)
    assert volta and sorted(L) == list(range(n))


def test_medidas():
    g = np.random.default_rng(1)
    P, T = g.normal(size=(300, 3)), np.arange(300).reshape(-1, 3)
    A = angulos(P, T)
    assert np.allclose(A.sum(1), 180)
    a, b, c = (np.linalg.norm(P[T[:, k]] - P[T[:, k - 1]], axis=1) for k in range(3))
    s = (a + b + c) / 2
    S = np.sqrt(s * (s - a) * (s - b) * (s - c))
    assert np.allclose(nota(P, T), 4 * 3**.5 * S / (a**2 + b**2 + c**2))
    assert np.allclose(raios(P, T), 8 * S**2 / (s * a * b * c))
    t = np.radians(A.min(1)); q = raios(P, T)
    assert (q <= 4 * np.sin(t / 2) * (1 - np.sin(t / 2)) + 1e-12).all()
    assert (q >= 8 * np.sin(t / 2)**2 * np.cos(t) - 1e-12).all()
