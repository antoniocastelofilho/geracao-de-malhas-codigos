"""Tests for the chapter on data structures and quality: python -m pytest tests"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import numpy as np
import pytest
from mate import Mate
from mate3 import Mate3, FACES
from shapes import angles, grade, radii


def test_mixed():
    C = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8), (4, 8, 7)]
    M = Mate(C)
    assert M.check() == (9, 13, 5, 1, 1, [])
    D = M.fans()
    L, f = D[4][0]
    assert f and len(L) == 5
    assert all(M.orig[h] == 4 for h in L)
    for a, b in zip(L, L[1:] + L[:1]):      # neighbors have a common side
        assert M.mate[M.prv[a]] == b
    L, f = D[1][0]
    assert not f and M.cel[L].tolist() == [1, 0]


def test_defects():
    M = Mate([(0, 1, 2), (0, 3, 4)])
    assert M.check()[-1] == [0]
    with pytest.raises(ValueError):
        Mate([(0, 1, 2), (0, 1, 3)])


def torus(m, n):
    v = lambda i, j: (i % m) * n + j % n
    return [(v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1))
            for i in range(m) for j in range(n)]


def test_torus_and_ring():
    assert Mate(torus(5, 4)).check() == (20, 40, 20, 0, 0, [])
    n = 6
    A = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    assert Mate(A).check()[3:] == (0, 2, [])


def test_faces_close():
    for k, F in FACES.items():
        assert Mate([list(f) for f in F]).check()[3:] == (2, 0, [])


def test_mixed_volume():
    # cube, pyramid on top, prism beside it and a tetrahedron on the pyramid
    X = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
                  (.5, .5, 1.7), (2, 0, .5), (2, 1, .5), (1.6, .5, 1.5)])
    C = [(0, 1, 2, 3, 4, 5, 6, 7), (4, 5, 6, 7, 8), (5, 6, 8, 11), (1, 5, 9, 2, 6, 10)]
    if np.linalg.det(X[[6, 8, 11]] - X[5]) < 0:
        C[2] = (6, 5, 8, 11)
    M = Mate3(C)
    for i, c in enumerate(C):               # faces point outward
        for h in range(M.ini[i], M.ini[i + 1]):
            Y = X[M.face[h]]
            n = np.cross(Y[1] - Y[0], Y[2] - Y[0])
            assert n @ (Y.mean(0) - X[list(c)].mean(0)) > 0
    assert sum(m >= 0 for m in M.mate) == 6
    assert M.star(6, 0) == {0, 1, 2, 3} and M.star(0, 0) == {0}
    L, turn = M.around(5, 6, 0)
    assert not turn and L in ([2, 1, 0, 3], [3, 0, 1, 2])


def test_full_turn():
    n = 5                                   # tetrahedra around an axis
    C = [(0, 1, 2 + i, 2 + (i + 1) % n) for i in range(n)]
    L, turn = Mate3(C).around(0, 1, 0)
    assert turn and sorted(L) == list(range(n))


def test_measures():
    g = np.random.default_rng(1)
    P, T = g.normal(size=(300, 3)), np.arange(300).reshape(-1, 3)
    A = angles(P, T)
    assert np.allclose(A.sum(1), 180)
    a, b, c = (np.linalg.norm(P[T[:, k]] - P[T[:, k - 1]], axis=1) for k in range(3))
    s = (a + b + c) / 2
    S = np.sqrt(s * (s - a) * (s - b) * (s - c))
    assert np.allclose(grade(P, T), 4 * 3**.5 * S / (a**2 + b**2 + c**2))
    assert np.allclose(radii(P, T), 8 * S**2 / (s * a * b * c))
    t = np.radians(A.min(1)); q = radii(P, T)
    assert (q <= 4 * np.sin(t / 2) * (1 - np.sin(t / 2)) + 1e-12).all()
    assert (q >= 8 * np.sin(t / 2)**2 * np.cos(t) - 1e-12).all()
